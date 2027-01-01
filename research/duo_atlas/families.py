"""The duoprism and duoantiprism families for p, q = 3..10: each full group and its subgroups on the same polygon pair.

A toroidal group acts on the torus angles (p1, p2) by x -> A x + t (four_d_vertex_generator.toroidal). The families:
  duoprism p,q      the full group [p,2,q] (dippic), or [[p,2,p]] (exdippic) when p = q;
  duoantiprism p,q  the full group of the p,q-duoantiprism (dappic), or its extension (exdappic) when p = q.
A subgroup H of the full group G belongs to the family when it lives on the same polygon pair: the rotations it induces
on each circle (from the elements that keep that circle's orientation and do not swap the circles) are as many as G's.
Smaller lattices belong to the smaller families. Only Bowers's ortho-toroidal kingdom (4) is kept: the swap
groups (his swirl-toroidal kingdom 5) and the oblique lattices (gyro-toroidal kingdom 6) are other families. Subgroups are taken up to conjugacy by the torus translations that
normalise G's translation lattice and by the reflections H, V (the chamber's mirrors); each is named by its class
(Bowers's name) and parameters.

    python3 families.py            writes families.json and families.md
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from four_d_vertex_generator import toroidal as T  # noqa: E402

I, H_, V_ = T._I, T._H, T._V


def closure(gens):
    return frozenset(T.torus_closure(gens))


def _mul(X, Y):
    return tuple(tuple(sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)) for i in range(2))


def act(A, s):
    return (A[0][0] * s[0] + A[0][1] * s[1], A[1][0] * s[0] + A[1][1] * s[1])


def comp(g, h):
    (A, s), (B, t) = g, h
    a = act(A, t)
    return _mul(A, B), ((a[0] + s[0]) % 1, (a[1] + s[1]) % 1)


def inv(g):
    A, t = g
    Ai = tuple(tuple(A[j][i] for j in range(2)) for i in range(2))      # (orthogonal: the transpose)
    a = act(Ai, t)
    return Ai, ((-a[0]) % 1, (-a[1]) % 1)


SQUARE = [T._I, T._H, T._V, T._NEG, T._SP, T._SM, T._RL, ((0, -1), (1, 0))]


def conj_gen(g, s, B=I):
    """b g b^-1 for b: x -> B x + s: the same group seen after the isometry b of the torus (and of R^4)."""
    b = (B, s)
    return comp(comp(b, g), inv(b))


def rot_orders(G):
    """The orders of the rotation groups induced on circles 1 and 2."""
    out = []
    for k, keep in ((0, (I, V_)), (1, (I, H_))):
        ts = {t[k] for A, t in G if A in keep}
        out.append(len(ts))
    return tuple(out)


def kingdom(G):
    """Bowers's kingdom of a toroidal group (toroidal.bowers_kingdom, on the group itself): 4 ortho-toroidal (it holds
    a reflection H or V, or its lattice is symmetric under H), 5 swirl-toroidal, 6 gyro-toroidal."""
    dirs = {A for A, _ in G}
    if H_ in dirs or V_ in dirs:
        return 4
    if T._SP in dirs or T._SM in dirs:
        return 5
    lattice = {t for A, t in G if A == I}
    for k, (a, b, c, d) in ((4, (-1, 0, 0, 1)), (5, (0, 1, 1, 0))):
        if all(((a * x + b * y) % 1, (c * x + d * y) % 1) in lattice for x, y in lattice):
            return k
    return 6


def bowers_name(key, prm, G):
    """Bowers's name of the group's class: the classes he splits by lattice (p1, p2: rectangular -> kidippic,
    dukipic; centred -> kidappic (Bowers's rename of dugypic), dukappic) and the swapturn groups (iodippic at (n, 0), iodugypic at (n, n))."""
    if key in ("trans", "flip"):
        lat = {t for A, t in G if A == I}
        rect = len(lat) == len({t[0] for t in lat}) * len({t[1] for t in lat})
        return {"trans": ("dukipic", "dukappic"), "flip": ("kidippic", "kidappic")}[key][0 if rect else 1]
    if key == "swapturn":
        a, b = prm
        return "iodippic" if b == 0 else "iodugypic" if a == b else f"{a},{b}-bigyroic"
    return T.CLASSES[key].bowers.split(";")[0].split("(")[0].split(",")[0].strip()


# Each symmetry's name for its polygon pair (as Bowers and Username5243 agreed on tisdukipic): the pair's stem, then
# the class ending (dippic, prodippic, kidappic, ...). The stem is the pair's duoprism acronym without "dip" (tis,
# thid, squip; tes for 4,4). A class with mirrors on one circle only (pro-) writes the chiral polygon (the free circle's)
# first, as Bowers's protisdip (ki3 x 4) and prositdip (ki4 x 3): the larger one first is its first stem, an i, then the
# smaller's (sit, pis, hat); the numeric form ("3,4-prodippic", Username5243's) takes that order too.
BOWERS_OWN = {(3, 4, "prodippic", 1): "protisdip", (3, 4, "prodippic", 2): "prositdip", (3, 4, "dukipic", 0): "tisdukipic"}


# the same-polygon stems of the symmetries (the confirmed list: triddippic, squiddippic), Klitzing's duoprism acronyms
# but for these (the shapes themselves are now titdip, sisdip)
GROUP_SAME = {3: "trid", 4: "squid"}


def pair_name(p, q, bowers, free):
    """-> (name, numeric name, Bowers's own name or None) of the class `bowers` on the p,q pair; free: the map's
    (circle 1 free, circle 2 free), the circles without a mirror."""
    import names as N                                   # (the acronym stems live with the shape names)
    chiral = 1 if free[0] and not free[1] else 2 if free[1] and not free[0] else 0
    if p == q:
        st = GROUP_SAME.get(p) or N.SHORT[(p, p)][:-3]
    elif chiral == 2:                                   # (the second polygon chiral: written first)
        f, s = N.STEM_F[q], N.STEM_F[p]
        st = f + ("" if f[-1] in "aeiou" else "i") + s
    else:
        st = N.SHORT[(p, q)][:-3]
    num = f"{q},{p}" if chiral == 2 and p != q else f"{p},{q}"
    return st + bowers, f"{num}-{bowers}", BOWERS_OWN.get((p, q, bowers, chiral if p != q else 0))


def full_group(kind, p, q):
    """The family's full group as a class instance (key, params): lattice across p1 from p, along p2 from q."""
    if kind == "duoprism":
        return ("full_p4mmu", (p,)) if p == q else ("fullrefl_p2mm", (q, p))
    return ("full_p4mms", (p,)) if p == q else ("fullrefl_c2mm", (q, p))


_DIR = {}


def dir_size(key):
    """The size of a class's directional group (its A's), from one small instance."""
    if key not in _DIR:
        c = T.CLASSES[key]
        for prm in itertools.product(range(0, 9), repeat=len(c.params)):
            try:
                if c.valid(*prm):
                    break
            except Exception:
                continue
        _DIR[key] = len({A for A, _ in closure(c.build(*prm))})
    return _DIR[key]


def candidates(order, rG):
    """Every class instance (in Table 6's ranges) whose order divides the full group's and whose lattice of
    translations could carry the family's circle rotations (a divisor of their product, at least half the larger)."""
    for key, c in T.CLASSES.items():
        d = dir_size(key)
        k = len(c.params)
        if k == 1:
            prms = ((n,) for n in range(1, order + 1))
        elif k == 2:
            prms = ((m, n) for m in range(order + 1) for n in range(order + 1) if m * n <= order or m * m + n * n <= order)
        else:
            prms = ((m, n, s) for m in range(1, order + 1) for n in range(1, order // m + 1) for s in range(-m, n + 1))
        for prm in prms:
            try:
                if not c.valid(*prm):
                    continue
                o = c.order(*prm)
            except Exception:
                continue
            lat = o // d
            if o <= order and order % o == 0 and (rG[0] * rG[1]) % lat == 0 and 2 * lat >= max(rG):
                yield key, prm, o


def family(kind, p, q):
    from math import lcm
    gk, gp = full_group(kind, p, q)
    G = closure(T.CLASSES[gk].build(*gp))
    rG = rot_orders(G)
    L = lcm(4 * p, 4 * q)

    def ints(g):                       # a torus map with its translation in units of 1/L
        A, t = g
        return A, (int(t[0] * L) % L, int(t[1] * L) % L)

    def cj(g, s, B):                   # b g b^-1, b = (B, s), all in units of 1/L (B orthogonal: B^-1 = B^T)
        A, t = g
        Bt = tuple(tuple(B[j][i] for j in range(2)) for i in range(2))
        A2 = _mul(_mul(B, A), Bt)
        u, v = act(B, t), act(A2, s)
        return A2, ((u[0] + s[0] - v[0]) % L, (u[1] + s[1] - v[1]) % L)

    Gi = {ints(g) for g in G}
    shifts = [(i * (L // (4 * q)), j * (L // (4 * p))) for i in range(4 * q) for j in range(4 * p)]
    found = []
    for key, prm, o in candidates(len(G), rG):
        raw = [(A, (t[0] % 1, t[1] % 1)) for A, t in T.CLASSES[key].build(*prm)]
        if any((x * L).denominator != 1 for _, t in raw for x in t):
            continue        # (a translation finer than the normaliser's grid: no conjugate of it lies in G)
        gens = [ints(g) for g in raw]
        hit = next(([cj(g, s, B) for g in gens] for B in SQUARE for s in shifts
                    if all(cj(g, s, B) in Gi for g in gens)), None)
        if hit is None:
            continue
        Hs = closure([(A, (Fr(t[0], L), Fr(t[1], L))) for A, t in hit])
        if len(Hs) != o or rot_orders(Hs) != rG or kingdom(Hs) != 4:
            continue
        Hi = frozenset(ints(g) for g in Hs)
        dup = next((v for v in found if v["order"] == o and
                    any(all(cj(g, s, B) in v["set"] for g in hit) for B in SQUARE for s in shifts)), None)
        if dup:
            dup["also"].append([key, list(prm)])
            continue
        found.append({"set": Hi, "key": key, "params": list(prm), "order": o, "index": len(G) // o,
                      "bowers": bowers_name(key, prm, Hs),
                      "symbol": T.CLASSES[key].symbol, "also": [],
                      "gens": [[A, [str(Fr(t[0], L)), str(Fr(t[1], L))]] for A, t in hit]})
    out = sorted(found, key=lambda v: (v["index"], v["key"], v["params"]))
    for v in out:
        del v["set"]
    return {"kind": kind, "p": p, "q": q, "full": T.toroidal_name(gk, *gp), "order": len(G), "groups": out}


if __name__ == "__main__":
    pairs = [(p, q) for p in range(3, 11) for q in range(p, 11)]
    if len(sys.argv) > 1:
        pairs = [tuple(map(int, a.split(","))) for a in sys.argv[1:]]
    res = []
    for p, q in pairs:
        for kind in ("duoprism", "duoantiprism"):
            f = family(kind, p, q)
            print(kind, p, q, f["order"], len(f["groups"]), flush=True)
            res.append(f)
    if len(sys.argv) == 1:
        json.dump(res, open(os.path.join(HERE, "families.json"), "w"), indent=1)
    else:
        for f in res:
            for g in f["groups"]:
                print("  ", g["index"], g["key"], g["params"], g["order"], g["bowers"], g["also"])
