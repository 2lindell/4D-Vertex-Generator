"""Quick OFF files for the two Asbethi families (the shape the Hyic Isogonals page names Asbethi, atlas
sisbethi_or_unnamed_1): family A at its seed of most even cell volumes (sisbethi_families.json, from
sisbethi_families_off.py), family B at the one of ~80 sample points of its volume (each read again) whose cell orbits'
volumes come closest to family A's (least sum of squared log differences, orbits of one type paired as fits best).
Generally similar, not matched exactly.

    cd research && python h4_atlas/sisbethi_families_quick.py
"""
import os, sys, json, pickle, itertools
from collections import defaultdict
import numpy as np, sympy as sp
from scipy.spatial import ConvexHull, cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
sys.path[:0] = [RES, os.path.join(RES, "hyic_atlas")]
import group as G
from symmap.definition import load
from symmap.sphere import _spec, Reader
from four_d_vertex_generator.off import compute_convex_hull, to_4off
import exactspec

S = load("ixitic"); X = pickle.load(open(os.path.join(HERE, "exact", "ixitic_exact.pkl"), "rb"))
E = np.load(os.path.join(RES, "hyic_atlas", ".elements_ixitic.npy")); C = G.sheet_cosets()
names = {a["key"]: a["name"] for a in S.shapes()}
KEY = next(k for k, v in names.items() if v == "sisbethi_or_unnamed_1")
pv = {(i, p): v for v, vol in enumerate(X["volumes"]) for i, p in vol["pieces"]}
fns = {i: [sp.lambdify([exactspec.B], e, "numpy") for e in _spec(S, i).exprs[4:]] for i in range(10)}
readers = {}


def vol_of(i, b):
    return pv.get((i, X["sheets"][i]["pid"].get(tuple(int(np.sign(float(f(b)))) for f in fns[i]))))


def polytope(x):
    V = E @ x
    t = cKDTree(V); keep, seen = [], set()
    for a in range(len(V)):
        if a in seen: continue
        seen |= set(t.query_ball_point(V[a], 1e-9)); keep.append(a)
    V = V[keep]; V /= np.linalg.norm(V[0])
    faces, cells = compute_convex_hull(V, tol=1e-9)
    cv = [sorted({v for f in c for v in faces[f]}) for c in cells]
    vols = []
    for c in cv:
        P = V[c] - V[c].mean(0); B = np.linalg.svd(P, full_matrices=False)[2][:3]
        vols.append(ConvexHull(P @ B.T).volume)
    cen = np.array([V[c].mean(0) for c in cv]); tr = cKDTree(cen)
    orb = -np.ones(len(cv), int); n = 0
    for a in range(len(cv)):
        if orb[a] >= 0: continue
        orb[tr.query(E @ cen[a])[1]] = n; n += 1
    vols = np.array(vols)
    ov = [(int((orb == o).sum()), len(cv[np.where(orb == o)[0][0]]), float(vols[orb == o].mean())) for o in range(n)]
    return V, faces, cells, ov, vols


def mismatch(oa, ob):
    ta, tb = defaultdict(list), defaultdict(list)
    for c, nv, vol in oa: ta[(c, nv)].append(vol)
    for c, nv, vol in ob: tb[(c, nv)].append(vol)
    if set(ta) != set(tb): return 1e9, {}
    tot, pairs = 0.0, {}
    for t in ta:
        pm = min(itertools.permutations(range(len(tb[t]))),
                 key=lambda p: sum((np.log(ta[t][a]) - np.log(tb[t][p[a]])) ** 2 for a in range(len(ta[t]))))
        tot += sum((np.log(ta[t][a]) - np.log(tb[t][pm[a]])) ** 2 for a in range(len(ta[t])))
        pairs[t] = pm
    return tot, pairs


J = json.load(open(os.path.join(HERE, "off", "sisbethi_families.json")))
xa = np.asarray(J["A"]["seed"], float)
VA, FA, CA, oa, va = polytope(xa)
rng = np.random.default_rng(1)
best = None
tried = 0
while tried < 80:
    i = int(rng.integers(10)); b = rng.dirichlet(np.ones(4))
    if vol_of(i, b) not in (14, 18):
        continue
    if i not in readers: readers[i] = Reader(S, i, _spec(S, i))
    if readers[i].read([b])[0] != KEY:
        continue
    tried += 1
    x = C[i] @ G.X @ b
    try:
        V, F, Cc, ob, vb = polytope(x)
    except Exception:
        continue
    m, pairs = mismatch(oa, ob)
    if best is None or m < best[0]:
        best = (m, i, b, x / np.linalg.norm(x), V, F, Cc, ob, vb, pairs)
m, i, b, xb, VB, FB, CB, ob, vb, pairs = best
open(os.path.join(HERE, "off", "sisbethi_family_B.off"), "w").write(to_4off(VB, FB, CB))
print(f"family B: best of {tried} samples, sum of squared log differences {m:.3f}", flush=True)
ta, tb = defaultdict(list), defaultdict(list)
for c, nv, vol in oa: ta[(c, nv)].append(vol)
for c, nv, vol in ob: tb[(c, nv)].append(vol)
L = ["# The two Asbethi families (ixitic)", "",
     "The shape the Hyic Isogonals page names Asbethi (atlas sisbethi_or_unnamed_1) is two non-congruent families "
     "with one arrangement key: family A in region volumes 0 and 10 (bounded by mestuthi, misrethi and apysbethi), "
     "family B in 14 and 18 (bounded by stotathi, gastethi, misrethi and apysbethi); 10 and 18 are copies of 0 and 14 "
     "under Ixoic's extra rotation.", "",
     "Family A is at its seed of most even cell volumes; family B at the best of 80 sample points of its volume for "
     "cell volumes generally like family A's (h4_atlas/sisbethi_families_quick.py). Both scaled to circumradius 1.", "",
     f"- `h4_atlas/off/sisbethi_family_A.off`: {len(VA)} vertices, {len(CA)} cells; seed "
     + ", ".join(f"{t:.9f}" for t in xa) + f"; largest cell / smallest {va.max() / va.min():.2f}",
     f"- `h4_atlas/off/sisbethi_family_B.off`: {len(VB)} vertices, {len(CB)} cells; sheet {i}, β = ("
     + ", ".join(f"{t:.6f}" for t in b) + "); seed " + ", ".join(f"{t:.9f}" for t in xb)
     + f"; largest cell / smallest {vb.max() / vb.min():.2f}", "",
     "Seeds are unit vectors in the H4 basis of hyic_atlas/group.py.", "",
     "| cells | vertices | family A volume | family B volume | B / A |", "|---|---|---|---|---|"]
for t in sorted(ta):
    for a_, bi in enumerate(pairs[t]):
        L.append(f"| {t[0]} | {t[1]} | {ta[t][a_]:.6f} | {tb[t][bi]:.6f} | {tb[t][bi] / ta[t][a_]:.2f} |")
open(os.path.join(HERE, "off", "sisbethi_families.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L[-16:]))
