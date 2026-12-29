"""The exact domain map of one ortho-toroidal group (a duoprism or duoantiprism group or a subgroup on the same
polygon pair).

Domain: the chamber of the reflections that normalise the group. A reflection keeping the torus is (H, (s, 0)) or
(V, (0, s)) on the angles (th -> s - th, or ps -> s - ps): mirror th = s/2. The normalising ones repeat every 1/(2a)
turn in th and 1/(2b) in ps, so the chamber is th in [m1, m1 + 1/(2a)], ps in [m2, m2 + 1/(2b)], and in R^4 the
tetrahedron with corners  c1 = e^{2 pi i m1} on circle 1, c1' = e^{2 pi i (m1 + 1/2a)}, c2, c2' on circle 2. Its four
faces lie on the four mirrors; its edges c1 c1' and c2 c2' are the polygons' circles (one radius 0: flat).

Since the hull's combinatorics depend on the angles alone (certify.py), the map's shapes are read at: the region (the
open chamber), the four faces (a mirror: one angle at its end, the other open), the four edges c_i c_j' (both angles at
ends), and the corners and two circle edges (flat). certify.py checks, exactly, that no wall crosses the open chamber
or a face.
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction as Fr
from math import gcd, lcm

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from four_d_vertex_generator import toroidal as T    # noqa: E402
from symmap.polytope import Group                    # noqa: E402
import certify as C                                  # noqa: E402
import families as F                                 # noqa: E402

I, Hm, Vm = T._I, T._H, T._V



def tet(w1, w2, size=0.47):
    """The chamber drawn true to shape: the flat tetrahedron on its four corners in R^4. c1, c1' are 2 pi w1 apart on
    circle 1 (chord 2 sin(pi w1)), c2, c2' 2 pi w2 apart on circle 2, and every corner of one circle is at a right
    angle to both of the other's (chord sqrt 2). The short edges' midpoints are cos(pi w1) and cos(pi w2) from the
    origin on perpendicular planes, so the edges lie sqrt(cos^2 + cos^2) apart, crossed at right angles. Scaled so
    its farthest corner is `size` from its centre."""
    w1, w2 = float(w1), float(w2)
    a, b = np.sin(np.pi * w1), np.sin(np.pi * w2)
    h = np.hypot(np.cos(np.pi * w1), np.cos(np.pi * w2))
    P = np.array([[a, 0, -h / 2], [-a, 0, -h / 2], [0, b, h / 2], [0, -b, h / 2]])
    return size * P / np.linalg.norm(P, axis=1).max()

def parse(gens):
    return [(tuple(map(tuple, A)), (Fr(t[0]), Fr(t[1]))) for A, t in gens]


def mirrors(G, L):
    """The normalising mirrors: -> (th places, ps places), in turns in [0, 1/2) (a mirror th = c is also th = c+1/2)."""
    Gs = set(G)
    out = []
    for B, k in ((Hm, 0), (Vm, 1)):
        places = []
        for j in range(2 * L):
            s = (Fr(j, 2 * L), Fr(0)) if k == 0 else (Fr(0), Fr(j, 2 * L))
            if all(F.conj_gen(g, s, B) in Gs for g in G):
                places.append(Fr(j, 4 * L) % Fr(1, 2))
        out.append(sorted(set(places)))
    return out


def chamber(G, p, q):
    L = 4 * lcm(p, q)
    th, ps = mirrors(G, L)
    a = len(th)        # mirrors th = m1 + k/(2a), k = 0..a-1 within a half turn
    b = len(ps)
    return (th[0], Fr(1, 2 * a)), (ps[0], Fr(1, 2 * b)), (a, b)


def seed(f1, f2, r=Fr(1, 2)):
    """The point at angles f1, f2 (turns) with r2^2 = r (numeric, for the hull readings)."""
    r1, r2 = np.sqrt(1 - float(r)), np.sqrt(float(r))
    return np.array([r1 * np.cos(2 * np.pi * float(f1)), r1 * np.sin(2 * np.pi * float(f1)),
                     r2 * np.cos(2 * np.pi * float(f2)), r2 * np.sin(2 * np.pi * float(f2))])


def group_of(G):
    E = [T.torus_map_matrix(A, t) for A, t in G]
    g = Group([sp.eye(4)], sp.eye(4))
    g.E = None
    g.Ef = np.array(E)
    g.gens = g.Ef
    g.Wf = np.eye(4)
    g.order = len(E)
    return g


def readings(G, p, q):
    (m1, w1), (m2, w2), ab = chamber(G, p, q)
    g = group_of(G)
    ins1, ins2 = m1 + w1 * Fr(2, 5), m2 + w2 * Fr(3, 7)           # (generic places inside)
    places = {
        "region": (ins1, ins2),
        "face th=" + str(m1): (m1, ins2), "face th=" + str(m1 + w1): (m1 + w1, ins2),
        "face ps=" + str(m2): (ins1, m2), "face ps=" + str(m2 + w2): (ins1, m2 + w2),
        "edge " + str((m1, m2)): (m1, m2), "edge " + str((m1, m2 + w2)): (m1, m2 + w2),
        "edge " + str((m1 + w1, m2)): (m1 + w1, m2), "edge " + str((m1 + w1, m2 + w2)): (m1 + w1, m2 + w2),
    }
    out = {}
    for name, (f1, f2) in places.items():
        keys = set()
        for r in (Fr(1, 5), Fr(1, 2), Fr(4, 5)):
            d = g.describe(seed(f1, f2, r))
            keys.add(None if d is None else (d["key"], d["signature"]))
        out[name] = sorted(keys, key=str)
    return {"chamber": [[str(m1), str(w1)], [str(m2), str(w2)]], "mirrors": ab, "shapes": out}, g


def same_across(g, which, y, f1, f2, w):
    """A zero line of one determinant at angle y (the other angle as at the seed f1, f2): the polychoron read just
    before it, on it and just after it (at three radii), the same? (Four points of a cell meeting a plane while the
    cell's hyperplane stays: the five-point determinant changes sign with no change of the hull.)"""
    keys = set()
    for d in (-1, 0, 1):
        for r in (Fr(1, 5), Fr(1, 2), Fr(4, 5)):
            a = float(y) + d * float(w) * 1e-3
            th, ps = (a, f2) if which == 0 else (f1, a)
            dd = g.describe(seed(th, ps, r))
            keys.add(None if dd is None else dd["key"])
    return len(keys) == 1 and None not in keys


def certify(G, g, p, q):
    """Every neighbouring-cell row at the region's seed: its determinant f(U) g(V) (rank 1) with its lines' places off
    the open chamber; and at each face's seed (one angle fixed at its mirror): the determinant in the free angle, its
    zeros off the face's open edge. -> (ok, notes)."""
    (m1, w1), (m2, w2), _ = chamber(G, p, q)
    Gl = list(G)
    M0 = lcm(*[x.denominator for _, t in Gl for x in t], 1)
    notes = []
    ok = True
    stats = {"exact": 0, "one sign": 0}
    mid1, mid2 = m1 + w1 * Fr(2, 5), m2 + w2 * Fr(3, 7)
    for f1, f2, fix in ((mid1, mid2, (None, None)), (m1, mid2, (m1, None)), (m1 + w1, mid2, (m1 + w1, None)),
                        (mid1, m2, (None, m2)), (mid1, m2 + w2, (None, m2 + w2))):
        M = lcm(M0, *[x.denominator for x in fix if x is not None])
        rows = g.candidate_rows(seed(f1, f2))
        seen = set()
        for row in rows:
            c, Phi = C.det_coeffs([Gl[i] for i in row], M, fix)
            if not c:
                continue           # (identically cohyperplanar: the five points stay on one hyperplane)
            key = tuple(sorted((k, str(v.as_expr())) for k, v in c.items()))
            if key in seen:
                continue
            seen.add(key)
            if fix == (None, None) and not C.rank1(c, Phi):
                if not C.one_sign(c, M, ((m1, m1 + w1), (m2, m2 + w2))):
                    ok = False
                    notes.append(f"row {row}: a curve changing sign inside")
                else:
                    stats["one sign"] += 1
                continue
            stats["exact"] += 1
            for which, (m, w) in enumerate(((m1, w1), (m2, w2))):
                if fix[which] is not None:
                    continue       # (this angle is fixed on the face)
                if fix != (None, None) and len({k[which] for k in c}) == 1:
                    continue
                for x in C.line_roots(c, M, which):
                    for y in ((x, (x + Fr(1, 2)) % 1) if isinstance(x, Fr) else (x, (x + 0.5) % 1)):
                        inside = (m < y < m + w) if isinstance(y, Fr) else (float(m) + 1e-12 < y < float(m + w) - 1e-12)
                        if inside and fix != (None, None) and not C.sign_change(c, M, which, y):
                            stats["touch"] = stats.get("touch", 0) + 1
                            continue           # (a double zero: the five points meet a hyperplane and part again)
                        if inside and same_across(g, which, y, f1, f2, w1 if which == 0 else w2):
                            stats["same"] = stats.get("same", 0) + 1
                            continue           # (the same polychoron on both sides and on it: no wall)
                        if inside:
                            ok = False
                            notes.append(f"row {row} at {(str(f1), str(f2))}: a zero {'th' if which == 0 else 'ps'}"
                                         f" = {y} inside")
    notes.append(f"{stats['exact']} determinants checked exactly, {stats['one sign']} of one sign"
                 + (f", {stats['touch']} zeros on a face that only touch" if stats.get("touch") else "")
                 + (f", {stats['same']} lines crossing with the same polychoron on both sides and on them"
                    if stats.get("same") else ""))
    return ok, notes


def certify_free(G, g, p, q, c1, c2):
    """certify() on a chamber one of whose angles no mirror bounds (the group's shapes do not depend on it): the same
    checks on the given box."""
    saved = globals()["chamber"]
    globals()["chamber"] = lambda *_: (c1, c2, None)
    try:
        return certify(G, g, p, q)
    finally:
        globals()["chamber"] = saved


def run(kind, p, q, groups=None):
    fam = F.family(kind, p, q) if groups is None else {"groups": groups}
    res = []
    for gr in fam["groups"]:
        if gr.get("gens"):
            G = F.closure([(tuple(map(tuple, A)), (Fr(t[0]), Fr(t[1]))) for A, t in gr["gens"]])
        else:
            G = F.closure(T.CLASSES[gr["key"]].build(*gr["params"]))
        R, g = readings(G, p, q)
        ok, notes = certify(G, g, p, q)
        R.update({"key": gr["key"], "params": gr["params"], "bowers": gr["bowers"], "order": gr["order"],
                  "certified": ok, "notes": notes[:20]})
        res.append(R)
        print(kind, p, q, gr["key"], gr["params"], gr["bowers"], R["mirrors"], "ok" if ok else "NOT OK",
              len({str(v) for v in R["shapes"].values()}), "distinct readings;", notes[-1], flush=True)
    return res


if __name__ == "__main__":
    for a in sys.argv[1:]:
        p, q = map(int, a.split(","))
        for kind in ("duoprism", "duoantiprism"):
            run(kind, p, q)
