"""The two polychoron families sharing sisbethi_or_unnamed_1's arrangement key (ixitic): family A in region volumes 0
and 10, family B in 14 and 18 (10 and 18 are their copies under Ixoic's extra rotation). The two seeds are chosen
together, each inside its own volume (every trial seed read again), so that corresponding cell orbits have volumes as
alike as possible (Nelder-Mead on the sum of squared log-volume differences, orbits of one type paired as fits best);
each written as a 4OFF file, with a table of the orbits' volumes side by side.

    cd research && python h4_atlas/sisbethi_families_off.py
Writes h4_atlas/off/sisbethi_family_{A,B}.off and h4_atlas/off/sisbethi_families.md.
"""
import os, sys, pickle, json
import numpy as np, sympy as sp
from collections import defaultdict
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
sys.path[:0] = [RES, os.path.join(RES, "hyic_atlas")]
import group as G
from symmap.definition import load
from symmap.sphere import _spec, Reader
from symmap.polytope import domain_samples
from four_d_vertex_generator.off import compute_convex_hull, to_4off
import exactspec

S = load("ixitic"); X = pickle.load(open(os.path.join(HERE, "exact", "ixitic_exact.pkl"), "rb"))
E = np.load(os.path.join(RES, "hyic_atlas", ".elements_ixitic.npy")); C = G.sheet_cosets()
names = {a["key"]: a["name"] for a in S.shapes()}
KEY = next(k for k, v in names.items() if v == "sisbethi_or_unnamed_1")
FAMILIES = {"A": 0, "B": 14}
fns = {i: [sp.lambdify([exactspec.B], e, "numpy") for e in _spec(S, i).exprs[4:]] for i in range(10)}
pv = {(i, p): v for v, vol in enumerate(X["volumes"]) for i, p in vol["pieces"]}


def vol_of(i, b):
    sig = tuple(int(np.sign(float(f(b)))) for f in fns[i])
    return pv.get((i, X["sheets"][i]["pid"].get(sig)))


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
        P = V[c]; P = P - P.mean(0); B = np.linalg.svd(P, full_matrices=False)[2][:3]
        vols.append(ConvexHull(P @ B.T).volume)
    return V, faces, cells, cv, np.array(vols)


def orbits(V, cv):
    cen = np.array([V[c].mean(0) for c in cv]); tr = cKDTree(cen)
    orb = -np.ones(len(cv), int); n = 0
    for a in range(len(cv)):
        if orb[a] >= 0: continue
        orb[tr.query(E @ cen[a])[1]] = n; n += 1
    return orb


Hf = G._cached("full", lambda: G._closure(G.REFL))
_tE = cKDTree(E.reshape(len(E), -1))
COSET = np.full(len(Hf), -1)
for _j, _g in enumerate(C):
    _d, _ = _tE.query((Hf @ _g.T).reshape(len(Hf), -1))
    COSET[_d < 1e-9] = _j
_tH = cKDTree(Hf.reshape(len(Hf), -1))


def locate(x):
    """the sheet and its beta holding the real point x: x folded into the H4 chamber by the mirrors, the fold's coset
    naming the sheet (a seed is free to cross from sheet to sheet inside its volume)."""
    y, g = np.array(x, float), np.eye(4)
    for _ in range(200):
        B = G.UNIT @ y
        if (B >= -1e-12).all():
            break
        k = int(np.argmax(B < -1e-12))
        y = y - 2 * (y @ G.UNIT[k]) * G.UNIT[k]
        g = g @ G.REFL[k]
    j = int(COSET[_tH.query(g.reshape(-1))[1]])
    b = G.UNIT @ y
    return j, b / b.sum()


import itertools


def start_point(v):
    for b in domain_samples(3000, 9):
        for i in range(10):
            if vol_of(i, b) == v:
                x = C[i] @ G.X @ b
                return x / np.linalg.norm(x)


readers = {}


def inside(x, v):
    j, b = locate(x)
    if vol_of(j, b) != v:
        return False
    if j not in readers:
        readers[j] = Reader(S, j, _spec(S, j))
    return readers[j].read([b])[0] == KEY           # (on the volume's edge the shape changes: never there)


def orbit_volumes(x):
    """[(cells, vertices, volume)] per cell orbit."""
    V, faces, cells, cv, vols = polytope(x)
    orb = orbits(V, cv)
    return [(int((orb == o).sum()), len(cv[np.where(orb == o)[0][0]]), float(vols[orb == o].mean()))
            for o in range(orb.max() + 1)]


def mismatch(oa, ob):
    """the sum of squared log-volume differences, orbits paired within each (cells, vertices) type as best fits."""
    ta, tb = defaultdict(list), defaultdict(list)
    for c, nv, vol in oa:
        ta[(c, nv)].append(np.log(vol))
    for c, nv, vol in ob:
        tb[(c, nv)].append(np.log(vol))
    if set(ta) != set(tb):
        return 1e3, {}
    tot, pairs = 0.0, {}
    for t in ta:
        best = min(itertools.permutations(range(len(tb[t]))),
                   key=lambda pm: sum((ta[t][a] - tb[t][pm[a]]) ** 2 for a in range(len(ta[t]))))
        tot += sum((ta[t][a] - tb[t][best[a]]) ** 2 for a in range(len(ta[t])))
        pairs[t] = best
    return tot, pairs


xA0, xB0 = start_point(FAMILIES["A"]), start_point(FAMILIES["B"])
BA = np.linalg.svd(np.outer(xA0, xA0))[0][:, 1:]
BB = np.linalg.svd(np.outer(xB0, xB0))[0][:, 1:]


def xs(p):
    a = xA0 + BA @ p[:3]
    b = xB0 + BB @ p[3:]
    return a / np.linalg.norm(a), b / np.linalg.norm(b)


def cost(p):
    xa, xb = xs(p)
    if not inside(xa, FAMILIES["A"]) or not inside(xb, FAMILIES["B"]):
        return 1e3
    try:
        return mismatch(orbit_volumes(xa), orbit_volumes(xb))[0]
    except Exception:
        return 1e3


res = minimize(cost, np.zeros(6), method="Nelder-Mead",
               options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 1500, "initial_simplex": np.vstack([np.zeros(6), 0.02 * np.eye(6)])})
xa, xb = xs(res.x)
print("matched: sum of squared log differences", round(res.fun, 6), flush=True)
out = {}
for fam, x in (("A", xa), ("B", xb)):
    v = FAMILIES[fam]
    if not inside(x, v):
        raise SystemExit(f"family {fam}: the seed left its volume")
    i, b = locate(x)
    V, faces, cells, cv, vols = polytope(x)
    orb = orbits(V, cv)
    path = os.path.join(HERE, "off", f"sisbethi_family_{fam}.off")
    open(path, "w").write(to_4off(V, faces, cells))
    out[fam] = {"sheet": i, "beta": b.tolist(), "seed": x.tolist(), "volume": v, "orbits": orbit_volumes(x),
                "ratio": float(vols.max() / vols.min()), "vertices": len(V), "cells": len(cells),
                "file": os.path.relpath(path, RES)}
_, PAIRS = mismatch(out["A"]["orbits"], out["B"]["orbits"])
L = ["# The two families with sisbethi_or_unnamed_1's arrangement key (ixitic)", "",
     "Family A lies in region volumes 0 and 10 (bounded by mestuthi, misrethi and apysbethi); family B in 14 and 18 "
     "(bounded by stotathi, gastethi, misrethi and apysbethi). 10 and 18 are copies of 0 and 14 under Ixoic's extra "
     "rotation. Same arrangement key and the same cells on the same kinds of symmetry axes, but not congruent.", "",
     "Both polytopes are scaled to circumradius 1. Written by h4_atlas/sisbethi_families_off.py.", ""]
for fam, d in out.items():
    L += [f"## Family {fam}: `{d['file']}`", "",
          f"{d['vertices']} vertices, {d['cells']} cells; sheet {d['sheet']}, β = (" + ", ".join(f"{t:.6f}" for t in d['beta'])
          + "); seed (unit, H4 basis of hyic_atlas/group.py) = (" + ", ".join(f"{t:.9f}" for t in d['seed']) + ").",
          f"Largest cell / smallest: {d['ratio']:.3f}.", ""]
L += ["## Cell volumes, corresponding orbits side by side", "",
      f"The two seeds were chosen together so that corresponding orbits' cells have volumes as alike as possible "
      f"(least sum of squared log differences: {res.fun:.6f}); orbits of one type are paired as fits best.", "",
      "| cells | vertices | family A volume | family B volume | B / A |", "|---|---|---|---|---|"]
ta, tb = defaultdict(list), defaultdict(list)
for c, nv, vol in out["A"]["orbits"]:
    ta[(c, nv)].append(vol)
for c, nv, vol in out["B"]["orbits"]:
    tb[(c, nv)].append(vol)
for t in sorted(ta):
    for a_, bi in enumerate(PAIRS[t]):
        L.append(f"| {t[0]} | {t[1]} | {ta[t][a_]:.6f} | {tb[t][bi]:.6f} | {tb[t][bi] / ta[t][a_]:.3f} |")
open(os.path.join(HERE, "off", "sisbethi_families.md"), "w").write("\n".join(L) + "\n")
json.dump(out, open(os.path.join(HERE, "off", "sisbethi_families.json"), "w"), indent=1)
