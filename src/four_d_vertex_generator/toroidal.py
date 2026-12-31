"""The 25 classes of toroidal groups of Rastanawi and Rote ("Towards a geometric understanding of the 4-dimensional
point groups", 2022, Table 6): the 4D point groups that keep a Clifford torus invariant.

A point (cos p1, sin p1, cos p2, sin p2) of the torus has angles (p1, p2) in the planes (x1, x2) and (x3, x4). Every
symmetry of the torus acts on the angles as x -> A x + t, with A one of the eight symmetries of the square (the
paper's Table 4: the identity, the flip -I, the reflections H = (-p1, p2) and V = (p1, -p2), the swaps S+ = (p2, p1)
and S- = (-p2, -p1), and the two swapturns) and t a translation. A class is fixed by which of these A occur (its
directional group), the lattice of translations, and for each reflection direction whether the group holds mirrors or
only glide reflections, as for the wallpaper groups. Here each class is built from generators of that form, with t in
units of 2 pi as exact fractions; the matrices act on R^4.

Bowers's names: his ortho-toroidal kingdom 4 (lattice aligned with the torus axes), swirl-toroidal kingdom 5 (aligned
with the diagonals) and gyro-toroidal kingdom 6 (oblique lattices: kigyroic, gyroic and the a,b-bigyroic G_a,b) split
these classes between them; the names given with each class are his, and `bowers_kingdom` tells which kingdom a group
falls in. (His kicoiloid and coiloid symmetries, the rounded gyroics, are continuous groups and not built here.)
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np

_I = ((1, 0), (0, 1))
_NEG = ((-1, 0), (0, -1))
_H = ((-1, 0), (0, 1))        # (-p1, p2): vertical invariant lines
_V = ((1, 0), (0, -1))        # (p1, -p2)
_SP = ((0, 1), (1, 0))        # torus swap S+ = (p2, p1)
_SM = ((0, -1), (-1, 0))      # alternate torus swap S- = (-p2, -p1)
_RL = ((0, 1), (-1, 0))       # swapturn (p2, -p1)
_Z = (Fraction(0), Fraction(0))

TorusMap = tuple[tuple[tuple[int, int], tuple[int, int]], tuple[Fraction, Fraction]]


def _t(a, b) -> TorusMap:
    return _I, (Fraction(a), Fraction(b))


def _rect(m: int, n: int) -> list[TorusMap]:
    """The rectangular lattice: n steps across p1, m steps along p2."""
    return [_t(Fraction(1, n), 0), _t(0, Fraction(1, m))]


def _rhomb(m: int, n: int) -> list[TorusMap]:
    return [*_rect(m, n), _t(Fraction(1, 2 * n), Fraction(1, 2 * m))]


def _tilt(big_m: int, big_n: int) -> list[TorusMap]:
    """The lattice on the diagonals: M steps along the principal diagonal, N along the secondary one."""
    return [_t(Fraction(1, big_m), Fraction(1, big_m)), _t(Fraction(1, big_n), -Fraction(1, big_n))]


def _tilt_rhomb(big_m: int, big_n: int) -> list[TorusMap]:
    a, b = Fraction(1, 2 * big_m), Fraction(1, 2 * big_n)
    return [*_tilt(big_m, big_n), _t(a + b, a - b)]


def _half_u(big_m: int) -> tuple[Fraction, Fraction]:      # half a step along the principal diagonal
    return Fraction(1, 2 * big_m), Fraction(1, 2 * big_m)


def _half_w(big_n: int) -> tuple[Fraction, Fraction]:      # half a step along the secondary diagonal
    return Fraction(1, 2 * big_n), -Fraction(1, 2 * big_n)


def _plus(a, b):
    return a[0] + b[0], a[1] + b[1]


@dataclass(frozen=True)
class ToroidalClass:
    key: str
    symbol: str                 # the paper's symbol (its box glyph spelled out) and wallpaper group
    title: str                  # the paper's name of the class
    bowers: str                 # Bowers's names for the groups of the class
    params: tuple[str, ...]
    order: Callable[..., int]
    valid: Callable[..., bool]  # the parameter range of Table 6 (duplications excluded)
    build: Callable[..., list[TorusMap]]


def _s_range(m: int, n: int) -> range:
    """The shear s of a torus translation group, -m/2 <= s <= (n - m)/2 (the paper's (20))."""
    return range(-(m // 2), (n - m) // 2 + 1)


def _trans(m, n, s):
    return [_t(Fraction(1, m), Fraction(1, m)), _t(Fraction(1, n) + Fraction(s, m * n), Fraction(s, m * n))]


CLASSES: dict[str, ToroidalClass] = {}


def _add(*args) -> None:
    c = ToroidalClass(*args)
    CLASSES[c.key] = c


_add("trans", "[ ] p1", "torus translation group (chiral)",
     "dukipic, dukappic (axis-aligned lattices); skipyric (swirl chiropyramid); kigyroic (oblique lattices)", ("m", "n", "s"),
     lambda m, n, s: m * n,
     lambda m, n, s: m >= 1 and n >= 1 and s in _s_range(m, n),
     _trans)
_add("flip", "[.] p2", "torus flip group (chiral)",
     "kidippic, kidappic (once dugypic; axis-aligned lattices); spyric (swirl pyramid); gyroic (oblique lattices)", ("m", "n", "s"),
     lambda m, n, s: 2 * m * n,
     lambda m, n, s: m >= 1 and n >= 1 and (m, n) not in ((1, 1), (2, 1)) and s in _s_range(m, n),
     lambda m, n, s: [*_trans(m, n, s), (_NEG, _Z)])
for _k, _wall, _bw in (("pm", "pm", "slipamic"), ("pg", "pg", "slipagic"), ("cm", "cm", "slicamic")):
    _rh = _k == "cm"
    for _sw, _A, _glyph, _who in (("swapm", _SM, "[\\]", _bw), ("swapp", _SP, "[/]", f"mirror image of {_bw}")):
        _add(f"{_sw}_{_k}", f"{_glyph} {_wall}", f"torus swap group, {'S-' if _A == _SM else 'S+'} (chiral)", _who,
             ("m", "n"),
             (lambda m, n: 2 * m * n) if _rh else (lambda m, n: 4 * m * n),
             ((lambda m, n: m >= 3 and n >= 2 and (m - n) % 2 == 0) if _A == _SM else
              (lambda m, n: m >= 2 and n >= 3 and (m - n) % 2 == 0)) if _rh else
             ((lambda m, n: m >= 2 and n >= 2) if _k == "pm" else
              ((lambda m, n: m >= 2 and n >= 1) if _A == _SM else (lambda m, n: m >= 1 and n >= 2))),
             # (parameters as in Table 6: the pm and pg groups on the lattice of 2m by 2n diagonal steps)
             (lambda m, n, A=_A, k=_k: [*_tilt_rhomb(m, n), (A, _Z)]) if _rh else
             (lambda m, n, A=_A, k=_k: [*_tilt(2 * m, 2 * n),
                                         (A, _Z if k == "pm" else (_half_u(2 * m) if A == _SP else _half_w(2 * n)))]))
_add("fullswap_p2mm", "[X] p2mm", "full torus swap group (chiral)", "xapmimic", ("m", "n"),
     lambda m, n: 8 * m * n, lambda m, n: m >= 2 and n >= 2,
     lambda m, n: [*_tilt(2 * m, 2 * n), (_SP, _Z), (_SM, _Z)])
_add("fullswap_p2mg", "[X] p2mg", "full torus swap group (chiral), mirrors along the principal diagonal",
     "xapmagic", ("m", "n"), lambda m, n: 8 * m * n, lambda m, n: m >= 2 and n >= 2,
     lambda m, n: [*_tilt(2 * m, 2 * n), (_SP, _Z), (_SM, _half_w(2 * n))])
_add("fullswap_p2gm", "[X] p2gm", "full torus swap group (chiral), mirrors along the secondary diagonal",
     "xapmagic (its mirror image)", ("m", "n"), lambda m, n: 8 * m * n, lambda m, n: m >= 2 and n >= 2,
     lambda m, n: [*_tilt(2 * m, 2 * n), (_SP, _half_u(2 * m)), (_SM, _Z)])
_add("fullswap_p2gg", "[X] p2gg", "full torus swap group (chiral)", "xapgagic", ("m", "n"),
     lambda m, n: 8 * m * n, lambda m, n: m >= 2 and n >= 2,
     lambda m, n: [*_tilt(2 * m, 2 * n), (_SP, _plus(_half_u(2 * m), _half_w(2 * n))),
                   (_SM, _plus(_half_u(2 * m), _half_w(2 * n)))])
_add("fullswap_c2mm", "[X] c2mm", "full torus swap group (chiral)", "xacmimic", ("m", "n"),
     lambda m, n: 4 * m * n, lambda m, n: m >= 3 and n >= 2 and (m - n) % 2 == 0,
     lambda m, n: [*_tilt_rhomb(m, n), (_SP, _Z), (_SM, _Z)])
_add("refl_pm", "[|] pm", "torus reflection group (achiral)", "prodippic", ("m", "n"),
     lambda m, n: 2 * m * n, lambda m, n: m >= 1 and n >= 1, lambda m, n: [*_rect(m, n), (_H, _Z)])
_add("refl_pg", "[|] pg", "torus reflection group (achiral)", "proadippic", ("m", "n"),
     lambda m, n: 2 * m * n, lambda m, n: m >= 1 and n >= 1,
     lambda m, n: [*_rect(m, n), (_H, (Fraction(0), Fraction(1, 2 * m)))])
_add("refl_cm", "[|] cm", "torus reflection group (achiral)", "prodappic", ("m", "n"),
     lambda m, n: 4 * m * n, lambda m, n: m >= 1 and n >= 1, lambda m, n: [*_rhomb(m, n), (_H, _Z)])
_add("fullrefl_p2mm", "[+] p2mm", "full torus reflection group (achiral)", "dippic", ("m", "n"),
     lambda m, n: 4 * m * n, lambda m, n: m >= n >= 1 and (m, n) != (1, 1),
     lambda m, n: [*_rect(m, n), (_H, _Z), (_V, _Z)])
_add("fullrefl_p2mg", "[+] p2mg", "full torus reflection group (achiral)", "adippic", ("m", "n"),
     lambda m, n: 4 * m * n, lambda m, n: m >= 1 and n >= 1 and (m, n) != (1, 1),
     lambda m, n: [*_rect(m, n), (_H, _Z), (_V, (Fraction(1, 2 * n), Fraction(0)))])
_add("fullrefl_p2gg", "[+] p2gg", "full torus reflection group (achiral)", "iodappic", ("m", "n"),
     lambda m, n: 4 * m * n, lambda m, n: m >= n >= 1 and (m, n) != (1, 1),
     lambda m, n: [*_rect(m, n), (_H, (Fraction(1, 2 * n), Fraction(1, 2 * m))),
                   (_V, (Fraction(1, 2 * n), Fraction(1, 2 * m)))])
_add("fullrefl_c2mm", "[+] c2mm", "full torus reflection group (achiral)", "dappic", ("m", "n"),
     lambda m, n: 8 * m * n, lambda m, n: m >= n >= 1 and (m, n) != (1, 1),
     lambda m, n: [*_rhomb(m, n), (_H, _Z), (_V, _Z)])
_add("swapturn", "[swapturn] p4", "torus swapturn group (achiral)",
     "iodippic at (a, b) = (n, 0), iodugypic at (n, n); bigyroic G_a,b (a,b-swapturnic, the "
     "a^2+b^2,a+b-bigyro) for a > b > 0", ("a", "b"),
     lambda a, b: 4 * (a * a + b * b), lambda a, b: a >= b >= 0 and a >= 2 and (a, b) != (2, 0),
     lambda a, b: [_t(Fraction(a, a * a + b * b), Fraction(b, a * a + b * b)),
                   _t(Fraction(b, a * a + b * b), Fraction(-a, a * a + b * b)), (_RL, _Z)])
_add("full_p4mmu", "[*] p4mmU", "full torus group, upright grid (achiral)", "exdippic", ("n",),
     lambda n: 8 * n * n, lambda n: n >= 3, lambda n: [*_rect(n, n), (_H, _Z), (_SP, _Z)])
_add("full_p4gmu", "[*] p4gmU", "full torus group, upright grid (achiral)", "exiodappic", ("n",),
     lambda n: 8 * n * n, lambda n: n >= 3,
     lambda n: [*_rect(n, n), (_RL, _Z), (_SP, (Fraction(1, 2 * n), -Fraction(1, 2 * n)))])
_add("full_p4mms", "[*] p4mmS", "full torus group, slanted grid (achiral)", "exdappic", ("n",),
     lambda n: 16 * n * n, lambda n: n >= 2, lambda n: [*_rhomb(n, n), (_H, _Z), (_SP, _Z)])
_add("full_p4gms", "[*] p4gmS", "full torus group, slanted grid (achiral); the grand antiprism's at n = 5",
     "exadapic", ("n",),
     lambda n: 16 * n * n, lambda n: n >= 2,
     lambda n: [*_rhomb(n, n), (_RL, _Z), (_SP, (Fraction(1, 2 * n), Fraction(0)))])


def torus_map_matrix(A, t) -> np.ndarray:
    """The 4 x 4 matrix of x -> A x + t on the torus angles (t in units of 2 pi)."""
    swap = A[0][0] == 0
    e, d = (A[0][1], A[1][0]) if swap else (A[0][0], A[1][1])
    matrix = np.zeros((4, 4))
    for k, (sign, angle) in enumerate(((e, 2 * np.pi * float(t[0])), (d, 2 * np.pi * float(t[1])))):
        c, s_ = np.cos(angle), np.sin(angle)
        matrix[2 * k:2 * k + 2, 2 * k:2 * k + 2] = np.array([[c, -s_ * sign], [s_, c * sign]])
    if swap:
        p = np.zeros((4, 4))
        p[0, 2] = p[1, 3] = p[2, 0] = p[3, 1] = 1.0
        matrix = matrix @ p
    return matrix


def toroidal_name(key: str, *params: int) -> str:
    return "toroidal_" + key + "".join(f"_{p}" for p in params)


def parse_toroidal_name(name: str) -> tuple[ToroidalClass, tuple[int, ...]] | None:
    body = name.removeprefix("toroidal_")
    for key in sorted(CLASSES, key=len, reverse=True):
        if body.startswith(key + "_"):
            try:
                params = tuple(int(x) for x in body[len(key) + 1:].split("_"))
            except ValueError:
                return None
            c = CLASSES[key]
            return (c, params) if len(params) == len(c.params) else None
    return None


def toroidal_generators(name: str) -> list[np.ndarray]:
    parsed = parse_toroidal_name(name)
    if parsed is None:
        raise ValueError(f"Invalid toroidal symmetry '{name}'")
    c, params = parsed
    if not c.valid(*params):
        raise ValueError(f"Parameters {params} are outside the range of {c.symbol} ({', '.join(c.params)})")
    if c.order(*params) > 20000:
        raise ValueError(f"{name}: order {c.order(*params)} is too large")
    return [np.eye(4), *(torus_map_matrix(A, t) for A, t in c.build(*params))]


def torus_closure(gens: list[TorusMap], limit: int = 100_000) -> set[TorusMap]:
    """The group the torus maps generate, exactly (translations mod 1)."""
    def mul(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(2)) for j in range(2)) for i in range(2))

    def comp(g, h):
        (A, s), (B, t) = g, h
        a = (A[0][0] * t[0] + A[0][1] * t[1], A[1][0] * t[0] + A[1][1] * t[1])
        return mul(A, B), ((a[0] + s[0]) % 1, (a[1] + s[1]) % 1)
    gens = [(A, (t[0] % 1, t[1] % 1)) for A, t in gens]
    e = (_I, _Z)
    seen, frontier = {e}, [e]
    while frontier:
        nxt = []
        for h in frontier:
            for g in gens:
                x = comp(g, h)
                if x not in seen:
                    seen.add(x)
                    nxt.append(x)
        if len(seen) > limit:
            raise ValueError("group too large")
        frontier = nxt
    return seen


def torus_signature(group: set[TorusMap]) -> tuple[int, int, dict[str, str]]:
    """Order, size of the directional group, and for each reflection direction present whether it has a mirror
    (a reflection with fixed points on the torus) or only glide reflections."""
    dirs = {A for A, _ in group}
    pattern = {}
    for label, A, fixed in (("H", _H, lambda t: t[1] == 0), ("V", _V, lambda t: t[0] == 0),
                            ("S+", _SP, lambda t: (t[0] + t[1]) % 1 == 0), ("S-", _SM, lambda t: (t[0] - t[1]) % 1 == 0)):
        if A in dirs:
            pattern[label] = "mirror" if any(B == A and fixed(t) for B, t in group) else "glide"
    return len(group), len(dirs), pattern


def bowers_kingdom(name: str) -> int:
    """Bowers's kingdom of a toroidal group: 4 (ortho-toroidal) when it holds the axis reflections H, V; 5
    (swirl-toroidal) when it holds the swaps S+, S- instead. Groups with neither (the classes p1, p2 and p4) go by
    their lattice of torus translations: 4 when symmetric under H, else 5 when symmetric under S+, else 6
    (gyro-toroidal: an oblique lattice)."""
    parsed = parse_toroidal_name(name)
    if parsed is None:
        raise ValueError(f"Invalid toroidal symmetry '{name}'")
    c, params = parsed
    group = torus_closure(c.build(*params))
    dirs = {A for A, _ in group}
    if _H in dirs or _V in dirs:
        return 4
    if _SP in dirs or _SM in dirs:
        return 5
    lattice = {t for A, t in group if A == _I}
    for kingdom, (a, b, cc, d) in ((4, (-1, 0, 0, 1)), (5, (0, 1, 1, 0))):
        if all(((a * x + b * y) % 1, (cc * x + d * y) % 1) in lattice for x, y in lattice):
            return kingdom
    return 6
