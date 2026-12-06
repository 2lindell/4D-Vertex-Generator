"""The polyhedral prism symmetries: [5,3,2] (dopic) and [4,3,2] (cupic) and their subgroups, as definitions.

Coordinates (x1, x2, x3, h): a 3D polyhedral group acts on x, the prism mirror z is h -> -h. Every group here is
{(g, 1): g in K1} u {(g, z): g in K2}, K1 a 3D group and K2 = K1 (the prisms) or a coset of K1 (the alter- and
antiprisms):

  dopic    Ih x {1,z}      prodopic  I x {1,z}       kidopic    I x 1 u (Ih - I) x z
  cupic    Oh x {1,z}      procupic  O x {1,z}       kicupic    O x 1 u (Oh - O) x z
  pyripic  Th x {1,z}      pyrapic   Th x 1 u (Oh - Th) x z
  tepic    Td x {1,z}      protepic  T x {1,z}       kitepic    T x 1 u (Td - T) x z
  tetappic Td x 1 u (Oh - Td) x z    protetapic T x 1 u (O - T) x z    kitetapic  T x 1 u (Th - T) x z

The domain (GUIDE 0): each is drawn on the chamber of its base's reflection group F: [5,3,2] (dopic, prodopic,
kidopic), [4,3,2] (cupic, procupic, kicupic, pyripic, pyrapic) or [3,3,2] (tepic, protepic, kitepic, tetappic,
protetapic, kitetapic). F normalises the group, so seeds x and f x (f in F) give congruent polytopes and F's chamber
holds every shape. For the [3,3,2] groups Oh normalises them too: the chamber's plane x3 = 0 (an Oh mirror, no Td
one) maps it onto itself with congruent shapes on either side, so each shape shows twice, mirrored across that
plane. One tetrahedron, no gluing: every face of the domain is a mirror of F.

The chamber's corners (W's columns, x = W b), so that b_k = 0 is mirror k of the diagram a-p-b-3-c-2-d:
  [4,3,2]: (1,1,1,0) (the 3-fold axis), (1,1,0,0) (2-fold), (1,0,0,0) (4-fold), (0,0,0,1) (the prism axis);
  [5,3,2]: (1,0,phi^2,0) (3-fold), (0,0,1,0) (2-fold), (0,1,phi,0) (5-fold), (0,0,0,1);
  [3,3,2]: (1,1,-1,0) (3-fold), (1,0,0,0) (2-fold), (1,1,1,0) (3-fold), (0,0,0,1): the mirrors x2 = x3, x1 = x2 and
           x2 = -x3, the tetrahedral chamber x1 >= x2 >= |x3|.
beta_k (the distance to mirror k) is b_k times corner k's distance to mirror k: M is diagonal.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import sympy as sp

from symmap.definition import RESEARCH, Symmetry

OUT = os.path.join(RESEARCH, "prism_atlas", "exact")
PHI = (1 + sp.sqrt(5)) / 2

GROUPS = {   # name: (family, K1, K2, bracket, order, the list's name)
    "dopic": ("dopic", "Ih", "Ih", "[5,3,2]", 240, "Dopic"),
    "prodopic": ("dopic", "I", "I", "[[5,3]+,2]", 120, "Prodopic"),
    "kidopic": ("dopic", "I", "Ih-I", "[5,3,2]+", 120, "Kidopic"),
    "cupic": ("cupic", "Oh", "Oh", "[4,3,2]", 96, "Cupic"),
    "procupic": ("cupic", "O", "O", "[[4,3]+,2]", 48, "Procupic"),
    "kicupic": ("cupic", "O", "Oh-O", "[4,3,2]+", 48, "Kicupic"),
    "pyripic": ("cupic", "Th", "Th", "[4,3+,2]", 48, "Pyripic"),
    "pyrapic": ("cupic", "Th", "Oh-Th", "[4,(3,2)+]", 48, "Pyrapic"),
    "tepic": ("tepic", "Td", "Td", "[3,3,2]", 48, "Tepic"),
    "protepic": ("tepic", "T", "T", "[[3,3]+,2]", 24, "Protepic"),
    "kitepic": ("tepic", "T", "Td-T", "[3,3,2]+", 24, "Kitepic"),
    "tetappic": ("tepic", "Td", "Oh-Td", "[3,3⩫2]", 48, "Tetappic"),
    "protetapic": ("tepic", "T", "O-T", "[[3,3]⩫2]", 24, "Protetapic"),
    "kitetapic": ("tepic", "T", "Th-T", "[3,3⩫2]+", 24, "Kitetapic"),
}


def _oh():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            m = sp.zeros(3)
            for i in range(3):
                m[i, p[i]] = s[i]
            out.append(m)
    return out


def _parity(m):
    p = [next(j for j in range(3) if m[i, j] != 0) for i in range(3)]
    return sp.combinatorics.Permutation(p).is_even


def _exact_q5(v):
    for den in (1, 2, 4):
        for b in range(-16, 17):
            a = den * v - b * 5 ** 0.5
            if abs(a - round(a)) < 1e-9:
                return (sp.Integer(round(a)) + b * sp.sqrt(5)) / den
    raise ValueError(f"not in Q(sqrt5)/4: {v}")


def _ih():
    n = [sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([PHI ** 2, PHI, -1])]
    R = [np.array((sp.eye(3) - 2 * u * u.T / (u.T * u)[0]).evalf(30), float) for u in n]
    seen = {tuple(np.round(np.eye(3), 7).ravel()): np.eye(3)}
    todo = [np.eye(3)]
    while todo:
        g = todo.pop()
        for r in R:
            h = r @ g
            k = tuple(np.round(h, 7).ravel())
            if k not in seen:
                seen[k] = h
                todo.append(h)
    assert len(seen) == 120, len(seen)
    return [sp.Matrix(3, 3, [sp.nsimplify(_exact_q5(v)) for v in g.ravel()]) for g in seen.values()]


def three_d(name):
    """The 3D group's elements (exact 3x3), by name: Oh, O, Td, T, Th; Ih, I; and differences such as Oh-Td."""
    if "-" in name:
        a, b = name.split("-")
        B_ = {tuple(m) for m in three_d(b)}
        return [m for m in three_d(a) if tuple(m) not in B_]
    if name in ("Ih", "I"):
        E = _ih()
        return E if name == "Ih" else [m for m in E if sp.simplify(m.det()) == 1]
    E = _oh()
    neg = lambda m: sum(1 for v in m if v < 0)   # noqa: E731
    return {"Oh": E,
            "O": [m for m in E if m.det() == 1],
            "Td": [m for m in E if neg(m) % 2 == 0],
            "T": [m for m in E if neg(m) % 2 == 0 and _parity(m)],
            "Th": [m for m in E if _parity(m)]}[name]


def elements(name):
    fam, k1, k2 = GROUPS[name][:3]
    out = []
    for K, e in ((k1, 1), (k2, -1)):
        for g in three_d(K):
            m = sp.zeros(4)
            m[:3, :3] = g
            m[3, 3] = e
            out.append(m)
    assert len(out) == GROUPS[name][4], (name, len(out))
    return out


def corners(fam):
    if fam == "tepic":
        return sp.Matrix([[1, 1, -1, 0], [1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 1]]).T
    if fam == "cupic":
        return sp.Matrix([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]]).T
    return sp.Matrix([[1, 0, PHI ** 2, 0], [0, 0, 1, 0], [0, 1, PHI, 0], [0, 0, 0, 1]]).T


def mirrors(fam):
    """Unit normals of the chamber's mirrors a, b, c, d (into the chamber)."""
    W = np.array(corners(fam).evalf(30), float)
    N = []
    for k in range(4):
        others = W[:, [j for j in range(4) if j != k]].T
        n = np.linalg.svd(others)[2][-1]
        n *= np.sign(n @ W[:, k])
        N.append(n / np.linalg.norm(n))
    return np.array(N)


def generator_basis(fam):
    """Q with Q n_k = r_k: the chamber's mirror normals here onto the generator's Coxeter roots for [p,3,2]
    (library._coxeter_roots), so a seed x here is Q x in the generator's basis for every group of the family."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(RESEARCH), "src"))
    from four_d_vertex_generator.library import _coxeter_roots
    R = _coxeter_roots(((0, 1, {"dopic": 5, "cupic": 4, "tepic": 3}[fam]), (1, 2, 3), (2, 3, 2)))
    R = R / np.linalg.norm(R, axis=1)[:, None]
    Q = R.T @ np.linalg.inv(mirrors(fam).T)
    assert np.allclose(Q @ Q.T, np.eye(4), atol=1e-9)
    return Q


_G = {}


def group(name):
    if name not in _G:
        from symmap.polytope import Group
        fam = GROUPS[name][0]
        _G[name] = Group(elements(name), corners(fam), 5 if fam == "dopic" else None)
    return _G[name]


def surfaces_path(name):
    return os.path.join(OUT, f"{name}_surfaces.json")      # (the name of S.out("surfaces"))


def make(name):
    fam = GROUPS[name][0]
    N = mirrors(fam)
    W = np.array(corners(fam).evalf(30), float)
    M = np.diag([N[k] @ W[:, k] for k in range(4)])      # (beta = M b)

    def surfaces(i):
        try:
            return json.load(open(surfaces_path(name)))["surfaces"]
        except FileNotFoundError:
            raise FileNotFoundError(f"run python -m symmap {name} surfaces first") from None

    def classify(i):
        G = group(name)
        return lambda pts, tol=1e-7: G.classify(pts, tol)

    def shapes():
        p = os.path.join(OUT, f"{name}_shapes.json")
        return json.load(open(p))["shapes"] if os.path.exists(p) else []

    gen = {"dopic": "h4_prismatic", "prodopic": "h4_ionic", "kidopic": "h4_prismatic_chiral",
           "cupic": "b4_prismatic_octahedral", "kicupic": "b4_prismatic_octahedral_chiral",
           "tepic": "b4_prismatic_tetrahedral", "kitepic": "b4_prismatic_tetrahedral_chiral"}.get(name, name)
    def seed_points():
        """The main symmetry's uniform points: for each set of ringed mirrors (the prism mirror d always, else the
        polytope is flat), beta = 1 on them and 0 on the others: every edge of the Wythoffian polytope then has the
        same length (2 beta with unit mirror normals)."""
        out = []
        for ring in itertools.product((0, 1), repeat=3):
            if any(ring):
                beta = np.array([*ring, 1.0])
                out.append(((beta / np.diag(M)).tolist(), "".join("abc"[k] for k in range(3) if ring[k]) + "d"))
        return out

    main = {"dopic": "Dopic", "cupic": "Cupic", "tepic": "Tepic"}[fam]
    return Symmetry(name=name, generator=gen, seed_points=seed_points, seed_points_name=main, seed_basis=generator_basis(fam).tolist(), family="prism", field="sqrt5" if fam == "dopic" else "Q", sheets=[f"pp_{name}"],
                    glue={}, out_dir=OUT, surfaces=surfaces, classify=classify, shapes=shapes, M=M.tolist(),
                    perm=None, syms=[], viewer="single", group=lambda: group(name),
                    notes=f"{GROUPS[name][5]} {GROUPS[name][3]}, order {GROUPS[name][4]}, on the {fam} chamber")


# ------------------------------------------------------------------------------------------------ the atlas's shapes
# Every shape of the list (pages/symmetry_list.txt) placed by where its seed lies on the chamber: the centre, the mirror
# faces b_k = 0 (k = 0, 1, 2) and the edges from the prism axis's corner to corners 2 (the p-fold axis), 1 (2-fold) and
# 0 (3-fold). None: no shape of its own there (the face reads the region's shape, the edge a wall's). The face b4 = 0
# (h = 0) and the corners are flat: no polychoron. The map itself decides each shape's kind (GUIDE 1.7).
PLACES = {"region": [.25, .25, .25, .25],
          "face0": [0, 1 / 3, 1 / 3, 1 / 3], "face1": [1 / 3, 0, 1 / 3, 1 / 3], "face2": [1 / 3, 1 / 3, 0, 1 / 3],
          "line2": [0, 0, .5, .5], "line1": [0, .5, 0, .5], "line0": [.5, 0, 0, .5]}
_CUP_LINES = {"line2": "Ope", "line1": "Cope", "line0": "Cupe"}
NAMES = {
    "dopic": {"region": "Griddip", "face0": "Tipe", "face1": "Sriddip", "face2": "Tiddip",
              "line2": "Ipe", "line1": "Iddip", "line0": "Dope"},
    "cupic": {"region": "Gircope", "face0": "Tope", "face1": "Sircope", "face2": "Ticcup", **_CUP_LINES},
    "pyripic": {"region": "Pysniccup", "face0": "Pyripe", "face2": "Ticcup", **_CUP_LINES},
    "pyrapic": {"region": "Pysna", "face0": "Pikap", "face1": "Sircope", "face2": "Ticcup", **_CUP_LINES},
    "tepic": {"region": "Gratettip", "face1": "Tuttip", "face2": "Ratettip", "line2": "Ope", "line0": "Tepe"},
    "tetappic": {"region": "Grateta", "face1": "Tutcup", "face2": "Rateta", "line2": "Ope", "line0": "Tetap"},
}
NAMES["prodopic"] = {**NAMES["dopic"], "region": "Sniddip"}
NAMES["kidopic"] = {**NAMES["dopic"], "region": "Sniddap"}
NAMES["procupic"] = {**NAMES["cupic"], "region": "Sniccup"}
NAMES["kicupic"] = {**NAMES["cupic"], "region": "Sniccap"}
NAMES["protepic"] = {**NAMES["tepic"], "region": "Snittip"}
NAMES["kitepic"] = {**NAMES["tepic"], "region": "Snittap"}
NAMES["protetapic"] = {**NAMES["tetappic"], "region": "Snitgyp"}
NAMES["kitetapic"] = {**NAMES["tetappic"], "region": "Snita", "face0": "Pyripe"}
# (two walls the list does not give under these symmetries: the polytope is the listed shape, found on the map here)
NOT_LISTED = {("pyrapic", "Sircope"), ("kitetapic", "Pyripe")}


def write_shapes(name):
    """<out_dir>/<name>_shapes.json: each named shape's seed (b), its key read there, its list kind. The shapes are
    placed by PLACES / NAMES on the [5,3,2] and [4,3,2] chambers; on the [3,3,2] chamber they are named by key from
    prism_atlas/known_keys.json (the same groups' shapes as first found on the [4,3,2] chamber: a shape's key depends
    on its group, not on the chamber it is drawn on), read at the centre, the faces' and edges' middles and on the
    plane x3 = 0."""
    G = group(name)
    out = []
    if GROUPS[name][0] != "tepic":
        for place, nm in NAMES[name].items():
            b = PLACES[place]
            info = G.describe(b, 1e-7)
            kind = "region" if place == "region" else "wall" if place.startswith("face") else "line"
            out.append({"name": nm, "key": info["key"], "kind": kind, "seed": b, "sheet": 0, "place": place,
                        "listed": (name, nm) not in NOT_LISTED})
    else:
        known = json.load(open(os.path.join(RESEARCH, "prism_atlas", "known_keys.json")))[name]
        e = np.eye(4)
        pts = [("region", np.array([1, 1, 2, 2]) / 6), ("wall", np.ones(4) / 4)]
        pts += [("wall", (np.ones(4) - e[k]) / 3) for k in range(3)]
        pts += [("line", (e[k] + e[3]) / 2) for k in range(3)]
        W = np.array(corners("tepic").evalf(20), float)
        # (the plane x3 = 0 inside: b1 = b3; its middle, and its edge with the pole)
        pts += [("wall", np.array([1, 1, 1, 1.5]) / 4.5), ("line", np.array([1, 0, 1, 2]) / 4)]
        seen = set()
        for kind, b in pts:
            info = G.describe(b, 1e-7)
            if info is None or info["key"] in seen:
                continue
            k = info["key"]
            if k not in known:
                raise ValueError(f"{name}: a shape at {b.round(3).tolist()} not found on the [4,3,2] chamber: {k}")
            seen.add(k)
            out.append({"name": known[k]["name"], "key": k, "kind": kind, "seed": b.tolist(), "sheet": 0,
                        "listed": known[k]["listed"]})
    os.makedirs(OUT, exist_ok=True)
    json.dump({"shapes": out}, open(os.path.join(OUT, f"{name}_shapes.json"), "w"), indent=1)
    return out
