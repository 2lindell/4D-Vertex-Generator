"""The two polychoron families sharing sisbethi_or_unnamed_1's arrangement key (ixitic): family A in region volumes 0
and 10, family B in 14 and 18 (10 and 18 are their copies under Ixoic's extra rotation). For each family, the seed in
its volume where the cells' volumes are most alike (Nelder-Mead on the spread of log cell volume, the seed kept inside
its volume by the exact surfaces' signs), written as a 4OFF file with a table of each cell orbit's volume.

    cd research && python h4_atlas/sisbethi_families_off.py
Writes h4_atlas/off/sisbethi_family_{A,B}.off and h4_atlas/off/sisbethi_families.md.
"""
import os, sys, pickle, json
import numpy as np, sympy as sp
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


out = {}
for fam, v in FAMILIES.items():
    start = None
    for b in domain_samples(3000, 9):
        for i in range(10):
            if vol_of(i, b) == v:
                start = (i, b); break
        if start: break
    i, b0 = start

    x0 = C[i] @ G.X @ b0
    x0 /= np.linalg.norm(x0)
    Bt = np.linalg.svd(np.outer(x0, x0))[0][:, 1:]       # (the seed moves in the chart at the start: x = x0 + Bt p)

    def x_of(p):
        x = x0 + Bt @ p
        return x / np.linalg.norm(x)

    readers = {}

    def cost(p):
        j, b = locate(x_of(p))
        if vol_of(j, b) != v:
            return 10.0
        if j not in readers:
            readers[j] = Reader(S, j, _spec(S, j))
        if readers[j].read([b])[0] != KEY:            # (on the volume's edge the shape changes: never there)
            return 10.0
        try:
            return float(np.std(np.log(polytope(x_of(p))[4])))
        except Exception:
            return 10.0
    res = minimize(cost, np.zeros(3), method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-8, "maxiter": 600, "initial_simplex": 0.02 * np.vstack([np.zeros(3), np.eye(3)])})
    x = x_of(res.x)
    i, b = locate(x)
    R = Reader(S, i, _spec(S, i))
    if R.read([b])[0] != KEY or vol_of(i, b) != v:
        raise SystemExit(f"family {fam}: the optimised seed left its volume")
    V, faces, cells, cv, vols = polytope(x)
    orb = orbits(V, cv)
    path = os.path.join(HERE, "off", f"sisbethi_family_{fam}.off")
    open(path, "w").write(to_4off(V, faces, cells))
    rows = sorted(({"cells": int((orb == o).sum()), "vertices": len(cv[np.where(orb == o)[0][0]]),
                    "volume": float(vols[orb == o].mean())} for o in range(orb.max() + 1)),
                  key=lambda r: (r["cells"], r["vertices"], r["volume"]))
    out[fam] = {"sheet": i, "beta": b.tolist(), "seed": (x / np.linalg.norm(x)).tolist(), "volume": v,
                "spread": float(np.std(np.log(vols))), "ratio": float(vols.max() / vols.min()), "rows": rows,
                "vertices": len(V), "cells": len(cells), "file": os.path.relpath(path, RES)}
    print(fam, "volume", v, "sheet", i, "log spread", round(out[fam]["spread"], 4), "max/min", round(out[fam]["ratio"], 3), flush=True)

L = ["# The two families with sisbethi_or_unnamed_1's arrangement key (ixitic)", "",
     "Family A lies in region volumes 0 and 10 (bounded by mestuthi, misrethi and apysbethi); family B in 14 and 18 "
     "(bounded by stotathi, gastethi, misrethi and apysbethi). 10 and 18 are copies of 0 and 14 under Ixoic's extra "
     "rotation. Same arrangement key and the same cells on the same kinds of symmetry axes, but not congruent.", "",
     "Each seed is the point of its volume where the cells' volumes are most alike (least spread of log volume, the "
     "polytope scaled to circumradius 1). Written by h4_atlas/sisbethi_families_off.py.", ""]
for fam, d in out.items():
    L += [f"## Family {fam}: `{d['file']}`", "",
          f"{d['vertices']} vertices, {d['cells']} cells; sheet {d['sheet']}, β = (" + ", ".join(f"{t:.6f}" for t in d['beta'])
          + "); seed (unit, H4 basis of hyic_atlas/group.py) = (" + ", ".join(f"{t:.9f}" for t in d['seed']) + ").",
          f"Largest cell / smallest: {d['ratio']:.3f}.", ""]
L += ["## Cell volumes by orbit", "", "| cells | vertices | family A volume | family B volume |", "|---|---|---|---|"]
for ra, rb in zip(out["A"]["rows"], out["B"]["rows"]):
    L.append(f"| {ra['cells']} | {ra['vertices']} | {ra['volume']:.6f} | {rb['volume']:.6f} |")
open(os.path.join(HERE, "off", "sisbethi_families.md"), "w").write("\n".join(L) + "\n")
json.dump(out, open(os.path.join(HERE, "off", "sisbethi_families.json"), "w"), indent=1)
