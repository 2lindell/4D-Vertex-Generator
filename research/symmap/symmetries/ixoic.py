"""Ixoic 5[[3+,4,3+]] = +-[I x O], 2880 rotations: ixitic's normaliser (ixitic and one more coset n), in no reflection
group (its elements need sqrt2 as well as sqrt5: entries (a + b sqrt2 + c sqrt5 + d sqrt10) / 4).

Domain (GUIDE 0, 3.0): the ten H4 chambers of ixitic's domain, glued by ixitic's own table (a chamber's neighbour
across a mirror is the same point on the sphere whichever group reads it), each sheet i the chamber C read under
g_i^-1 (ixoic) g_i, the atlas's sheets ixo0..ixo9. Ixoic's own domain is half of it and cannot be a tetrahedron (a
tetrahedron of mirrors needs a reflection group), so the whole is kept: every ixoic shape appears exactly twice in
it, once as itself and once as its copy under n, which the viewer's halving cut tells apart.

Field Q(sqrt2, sqrt5), as one root s = sqrt2 + sqrt5 (symmap.field). Each sheet's group is exact in root
coordinates (y = UNIT x, vertex = (UNIT g X) beta: a linear image of the true orbit, the same hull and arrangement
key), cached in <out_dir>/ixoic_elements_<i>.json. Its walls' surfaces come from the group (`python -m symmap ixoic
surfaces`: <out_dir>/ixoic_surfaces_<i>.json, each sheet checked for completeness), and its classifier is the group's
(the atlas's keys: checked against the atlas's seeds)."""
import json
import os
import sys

import numpy as np

from symmap.definition import RESEARCH, Symmetry

HY = os.path.join(RESEARCH, "hyic_atlas")
OUT = os.path.join(RESEARCH, "h4_atlas", "exact")
SIGMA = json.load(open(os.path.join(HY, "ixitic_sheet_glue.json")))["sigma"]
_GROUPS = {}


def _exact_entry(v):
    """v as (a + b sqrt5) / 2 (an H4 entry) or (a + b sqrt2 + c sqrt5 + d sqrt10) / 4 (ixoic's), exactly."""
    import sympy as sp
    for b in range(-64, 65):
        a = 2 * v - b * 5 ** 0.5
        if abs(a - round(a)) < 1e-8:
            return (sp.Integer(round(a)) + b * sp.sqrt(5)) / 2
    import group as G
    return G._exact_q25(v)


def group(i=0):
    """Sheet i's group (symmap.polytope.Group): g_i^-1 (ixoic) g_i on the chamber, exact, in root coordinates."""
    if i in _GROUPS:
        return _GROUPS[i]
    import sympy as sp
    if HY not in sys.path:
        sys.path.insert(0, HY)
    import group as G
    from symmap.field import field
    from symmap.polytope import Group
    path = os.path.join(OUT, f"ixoic_elements_{i}.json")
    if os.path.exists(path):
        E = [sp.Matrix(4, 4, [sp.sympify(t) for t in row]) for row in json.load(open(path))]
    else:
        base = G._cached("ixoic", lambda: G._closure(G._ixitic_generators("ixoic")))
        g = G.sheet_cosets()[i]
        Ei = np.einsum("ji,njk,kl->nil", g, base, g)        # (g^-1 E g, g orthogonal)
        E = [sp.Matrix(4, 4, [_exact_entry(v) for v in (G.UNIT @ e @ G.X).ravel()]) for e in Ei]
        os.makedirs(OUT, exist_ok=True)
        json.dump([[sp.sstr(t) for t in M] for M in E], open(path, "w"))
    Ef = np.array([np.array(M.evalf(30), float) for M in E])
    gens = None                                         # (a few elements generating the group: the classifier's
    for n_ in range(4, 12):                             #  classes under all 2880 as generators take minutes a seed)
        pick = Ef[np.random.default_rng(n_).choice(len(Ef), n_, replace=False)]
        if len(G._closure(list(pick))) == len(Ef):
            gens = pick
            break
    _GROUPS[i] = Group(E, sp.eye(4), field("sqrt2,sqrt5"), gens=gens)
    return _GROUPS[i]


def surfaces(i):
    """Sheet i's wall surfaces, from its group (`python -m symmap ixoic surfaces`)."""
    return json.load(open(os.path.join(OUT, f"ixoic_surfaces_{i}.json")))["surfaces"]


def classify(i):
    G = group(i)
    return lambda pts, tol=1e-7: G.classify(pts, tol)


def shapes():
    """The atlas's ixoic shapes (hyic_atlas/ixitic_offs.py with GROUP ixoic: the merged numerical maps, the crossing
    searches and the half-turns' fixed lines), as the Hyic Isogonals page lists them."""
    if HY not in sys.path:
        sys.path.insert(0, HY)
    import ixitic_offs
    ixitic_offs.GROUP = "ixoic"
    return [{"name": r["name"], "key": r["key"], "kind": r["kind"], "seed": r["seed"],
             "sheet": int(str(r["sheet"]).replace("ixo", ""))} for r in ixitic_offs.shapes()]


SYMMETRY = Symmetry(
    name="ixoic", family="h4", field="sqrt2,sqrt5",
    sheets=[f"ixoic{i}" for i in range(10)],
    glue={(i, k): (SIGMA[k][i], k, None) for k in range(4) for i in range(10)},
    out_dir=OUT,
    surfaces=surfaces, classify=classify, shapes=shapes, group=group,
    M=np.eye(4).tolist(), perm=None,
    viewer="sheets",
)
