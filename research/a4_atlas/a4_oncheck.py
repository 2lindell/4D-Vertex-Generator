"""A sheet's points step checked for completeness: every distinct point of its points cache tested on every curve,
first on the curve's surfaces (one evaluation of each surface at every point), then the few on all of them on the
curve's own generators. A point on a curve where a surface neither holding the curve nor degenerate on it passes is a
crossing of the curve, so must be among its points; one that is not is a crossing the point step lost. Found so on
ixoic sheet 5: curves 141 and 182 had lost (sqrt2/2, 0, 0, 1 - sqrt2/2) to an earlier a4_fieldsolve.

    python a4_oncheck.py ixoic5        (the curves listed are to be taken out of the cache and solved again)
"""
import sys, json, time
import numpy as np, sympy as sp
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a4_curves as AC, exactspec
from datapath import DP
g = sys.argv[1]
SP = exactspec.get(g); AC.set_spec(SP)
st = json.load(open(DP(f"a4_curves_{g}_stage1.json")))["curves"]
pc = json.load(open(DP(f"a4_curves_{g}_points.json")))["curves"]
B = sp.symbols("b1:5"); s_ = sp.Symbol("s")
X = np.array(sorted({tuple(round(float(x), 10) for x in p["beta"]) for c in pc.values() for p in c["points"]}))
print(len(X), "distinct points;", len(pc), "curves cached", flush=True)


import a4_fieldsolve as FS
S0 = float(AC.ROOTVAL)


def rel(expr_str, Y):
    """The polynomial (b1..b4, s; Singular's writing) at the points Y, relative to its terms' size (fast parser)."""
    P = FS.parse(expr_str.replace(" ", ""), FS.mp.mpf(S0), nv=4)
    if not P or not any(any(e) for e in P):
        return None
    mons = np.array(list(P.keys())); cs = np.array([float(v) for v in P.values()])
    T = cs[None, :] * np.prod(Y[:, None, :] ** mons[None, :, :], axis=2)
    return np.abs(T.sum(axis=1)) / (np.abs(T).sum(axis=1) + 1e-300)


polys = [SP.poly_str(e) for e in SP.exprs]
R = [rel(p, X) for p in polys]                     # (each surface at every point)
flag = []
t = time.time()
for i, cur in enumerate(st):
    e = pc.get(cur["ideal"])
    if e is None:
        continue
    mask = np.ones(len(X), bool)
    for k in cur["on"]:
        mask &= R[k] < 1e-9
    idx = np.nonzero(mask)[0]
    if not len(idx):
        continue
    Y = X[idx]
    worst = np.zeros(len(Y))
    for gs in cur["ideal"].split(","):
        if gs.strip() == "0":
            continue
        r = rel(gs, Y)
        if r is not None:
            worst = np.maximum(worst, r)
    have = np.array([[float(x) for x in p["beta"]] for p in e["points"]]) if e["points"] else np.zeros((0, 4))
    skip = set(cur["on"]) | {int(d) for d in e.get("degenerate", []) if str(d).isdigit()}
    for k, w in zip(idx, worst):
        if w < 1e-10 and (not len(have) or np.abs(have - X[k]).max(axis=1).min() > 1e-7):
            # (only where a surface neither holding the curve nor marked degenerate on it passes through the point:
            #  there the curve crosses it, so the point must be among the curve's. A point on a piece lying in a
            #  surface (a chamber edge on a whole curve) is not a crossing)
            cross = [j for j in range(len(polys)) if j not in skip and R[j] is not None and R[j][k] < 1e-9]
            if cross:
                flag.append((i, X[k].round(6).tolist(), float(w), cross[:6]))
    if i % 100 == 0:
        print(f"  curve {i} ({time.time()-t:.0f}s)", flush=True)
print(len(flag), "points on a curve but missing from it;", len(set(f[0] for f in flag)), "curves")
for f in flag[:25]:
    print(" ", f)
print("curves:", sorted(set(f[0] for f in flag)))
