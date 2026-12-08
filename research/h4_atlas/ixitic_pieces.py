"""Which pieces of one ixitic shape are the same polychoron, and which are different shapes with one arrangement.

A polychoron at a generic seed of a piece has exactly ixitic's symmetry, so a congruence between two of them
normalizes ixitic: it is in Ixoic, the normalizer (ixitic and one more coset n; no reflection normalizes +-[IxT],
which would swap I and T). So two pieces of a shape are one shape exactly when n carries one onto the other; pieces
nothing joins are different shapes, though their cells, faces and edges match (the arrangement key the atlas names
by).

Pieces, from the viewer's drawn data (ixitic_map.json), on the sphere:
- regions: the glued volumes (ixitic_exact.pkl), n on them by carrying sample points;
- walls and lines: the drawn meshes and polylines taken back onto the sphere (the chart is gnomonic: x ~ M [q; 1],
  M fitted to the map's seeds), joined where they touch, and across the domain's glued faces (a piece of a wall going
  on through a glued face is one piece: some element of ixitic carries the one rim onto the other);
- points: each point.
Then n carries each piece's points, folded back into the domain by ixitic, onto some piece; pieces joined by n are one
shape.

    cd research && python h4_atlas/ixitic_pieces.py      -> h4_atlas/exact/ixitic_pieces.json
"""
import os, sys, json, pickle
from collections import defaultdict, Counter
import numpy as np, sympy as sp
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
sys.path[:0] = [RES, os.path.join(RES, "hyic_atlas"), os.path.join(RES, "a4_atlas")]
import group as G
from symmap.definition import load
from symmap.sphere import _spec
from symmap.polytope import domain_samples
import exactspec

S = load("ixitic"); X = pickle.load(open(os.path.join(HERE, "exact", "ixitic_exact.pkl"), "rb"))
E = np.load(os.path.join(RES, "hyic_atlas", ".elements_ixitic.npy")); C = G.sheet_cosets()
fns = {i: [sp.lambdify([exactspec.B], e, "numpy") for e in _spec(S, i).exprs[4:]] for i in range(10)}
pv = {(i, p): v for v, vol in enumerate(X["volumes"]) for i, p in vol["pieces"]}
Hf = G._cached("full", lambda: G._closure(G.REFL))
_tE = cKDTree(E.reshape(len(E), -1))
COSET = np.full(len(Hf), -1)
for _j, _g in enumerate(C):
    _d, _ = _tE.query((Hf @ _g.T).reshape(len(Hf), -1))
    COSET[_d < 1e-9] = _j
_tH = cKDTree(Hf.reshape(len(Hf), -1))
IXO = G._cached("ixoic", lambda: G._closure(G._ixitic_generators("ixoic")))
N = next(g for g in IXO if _tE.query(g.reshape(-1))[0] > 1e-6)     # (one element of Ixoic outside ixitic)


def locate(x):
    y, g = np.array(x, float), np.eye(4)
    for _ in range(400):
        B = G.UNIT @ y
        if (B >= -1e-13).all():
            break
        k = int(np.argmin(B))
        y = y - 2 * (y @ G.UNIT[k]) * G.UNIT[k]
        g = g @ G.REFL[k]
    j = int(COSET[_tH.query(g.reshape(-1))[1]])
    b = np.clip(G.UNIT @ y, 0, None)
    return j, b / b.sum()


def vol_at(x):
    j, b = locate(x)
    return pv.get((j, X["sheets"][j]["pid"].get(tuple(int(np.sign(float(f(b)))) for f in fns[j]))))


def real(i, b):
    x = C[i] @ G.X @ np.asarray(b, float)
    return x / np.linalg.norm(x)


# ---------------------------------------------------------------- regions: n on the glued volumes
perm = {}
samples = domain_samples(4000, 5)
for v in range(len(X["volumes"])):
    imgs = Counter()
    for b in samples:
        for i in range(10):
            if pv.get((i, X["sheets"][i]["pid"].get(tuple(int(np.sign(float(f(b)))) for f in fns[i])))) == v:
                imgs[vol_at(N @ real(i, b))] += 1
        if sum(imgs.values()) >= 12:
            break
    assert len(imgs) == 1, (v, dict(imgs))
    perm[v] = next(iter(imgs))
assert sorted(perm.values()) == sorted(perm), "n does not permute the volumes"

# ---------------------------------------------------------------- the chart, back onto the sphere
from symmap.sheets import embed, Chart
M = json.load(open(os.path.join(HERE, "exact", "ixitic_map.json")))
dim = {t["id"]: t["dim"] for t in M["types"]}
sigma = [[S.glue[(i, k)][0] for i in range(10)] for k in range(4)]
h, _inside, big = embed(sigma, G.REFL, C, E, G.X)
BIG = np.array([h[i] @ G.X @ np.eye(4)[k] for i, k in big])
chart = Chart(BIG, up=next((m for m, (_i, k) in enumerate(big) if k == 0), 0))


def sph(q):
    """the chart's points back on the sphere (it is gnomonic: x / (x . c) = c + F^T (q / s + mid))."""
    q = np.atleast_2d(np.asarray(q, float))
    y = chart.c[None, :] + (q / chart.s + chart.mid) @ chart.F
    return y / np.linalg.norm(y, axis=1)[:, None]


chk = max(np.abs(np.array(chart(x)) - np.asarray(e["q"])).max() for e in M["examples"]
          for x in sph([e["q"]]))
print(f"chart round trip on the seeds: worst {chk:.1e}")
corners = BIG / np.linalg.norm(BIG, axis=1)[:, None]
Ainv = np.linalg.inv(corners.T)                         # (x in the domain: its coordinates on the corners all >= 0)
# (the map's seeds in the domain: on the sphere, read for their volume, so a region's n-image can be checked too)


def into_domain(P, tol=1e-7):
    """each point of P carried by the ixitic element that puts it in the domain (the first, if on a glued face)."""
    out = np.full_like(P, np.nan)
    for a, x in enumerate(P):
        W = (E @ x) @ Ainv.T
        ok = np.where(W.min(1) >= -tol)[0]
        if len(ok):
            out[a] = E[ok[0]] @ x
    return out


def pieces(parts, tol):
    """parts: [array of sphere points]; joined where they come within tol, and across the glued faces."""
    allp = np.vstack(parts)
    own = np.concatenate([np.full(len(p), n_) for n_, p in enumerate(parts)])
    par = list(range(len(parts)))

    def find(a):
        while par[a] != a:
            a = par[a]
        return a
    tr = cKDTree(allp)
    for a, b_ in tr.query_pairs(tol):
        par[find(own[a])] = find(own[b_])
    W = allp @ Ainv.T                                   # (points on an outer face: every other image in the domain)
    rim = np.where(W.min(1) < 1e-6)[0]
    for a in rim:
        Y = E @ allp[a]
        ok = (Y @ Ainv.T).min(1) >= -1e-7
        for y in Y[ok]:
            d, j = tr.query(y)
            if d < tol:
                par[find(own[a])] = find(own[j])
    comp = defaultdict(list)
    for n_ in range(len(parts)):
        comp[find(n_)].append(n_)
    return [np.vstack([parts[n_] for n_ in c]) for c in comp.values()]


def classes(pcs, tol, m=300):
    """pieces joined by n: each piece's points carried by n and folded back, landing on the nearest piece."""
    allp = np.vstack(pcs)
    own = np.concatenate([np.full(len(p), n_) for n_, p in enumerate(pcs)])
    tr = cKDTree(allp)
    par = list(range(len(pcs)))

    def find(a):
        while par[a] != a:
            a = par[a]
        return a
    maps, worst = {}, 0.0
    rng = np.random.default_rng(0)
    for n_, P in enumerate(pcs):
        sub = P[rng.choice(len(P), min(m, len(P)), replace=False)]
        Y = into_domain(sub @ N.T)
        Y = Y[~np.isnan(Y[:, 0])]
        d, j = tr.query(Y)
        land = Counter(own[j[d < tol]])
        maps[n_] = ({int(k_): int(c_) for k_, c_ in land.items()}, float(np.median(d)))
        tgt = land.most_common(1)[0][0] if land else None
        if tgt is not None:
            par[find(n_)] = find(tgt)
    cl = defaultdict(list)
    for n_ in range(len(pcs)):
        cl[find(n_)].append(n_)
    return list(cl.values()), maps


out = {"n_on_volumes": perm, "shapes": {}}
report = []
# regions
vols = defaultdict(list)
for v, vol in enumerate(X["volumes"]):
    vols[vol["key"]].append(v)
ident = {}
for t in M["types"]:
    ident[t["key"]] = t["id"]
for key, vs in vols.items():
    sid = ident.get(key, key)
    par = {v: v for v in vs}
    for v in vs:
        par[v] = min(par[v], par.get(perm[v], perm[v]))
    cl = defaultdict(list)
    for v in vs:
        cl[min(v, perm[v])].append(v)
    out["shapes"][sid] = {"dim": "region", "pieces": len(vs), "shapes": len(cl), "classes": list(cl.values())}
# walls
wparts = defaultdict(list)
for w in M["walls"]:
    V = np.asarray(w["verts"], float)
    F = np.asarray(w["faces"], int)
    # (a wall's entry: its faces' triangles; split into connected meshes by shared vertices)
    tr = cKDTree(V)
    par = list(range(len(V)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for f in F:
        for a in f[1:]:
            par[find(a)] = find(f[0])
    for a, b_ in tr.query_pairs(1e-6):
        par[find(a)] = find(b_)
    comp = defaultdict(list)
    for a in range(len(V)):
        comp[find(a)].append(a)
    for c in comp.values():
        wparts[w["id"]].append(sph(V[c]))
lparts = defaultdict(list)
for l in M["lines"]:
    lparts[l["id"]].append(sph(np.asarray(l["pts"], float)))
pparts = defaultdict(list)
for p in M["points"]:
    bt, _, sh = p["beta"].partition(" · sheet ")
    pparts[p["id"]].append(sph(np.array([p["q"]])))
for kind_, parts, tol in (("wall", wparts, 2e-3), ("line", lparts, 2e-3), ("point", pparts, 1e-4)):
    for sid, ps in parts.items():
        pcs = pieces(ps, tol)
        cl, maps = classes(pcs, tol * 5 if kind_ != "point" else 1e-4)
        out["shapes"][sid] = {"dim": kind_, "pieces": len(pcs), "shapes": len(cl),
                              "classes": [[int(t) for t in c_] for c_ in cl], "n_maps": {str(k): v for k, v in maps.items()},
                              "sizes": [len(p) for p in pcs]}
for sid, o in sorted(out["shapes"].items(), key=lambda t: (t[1]["dim"], t[0])):
    if o["pieces"] > 1:
        print(f"{o['dim']:6s} {sid:14s} pieces {o['pieces']}, shapes {o['shapes']}: {o['classes']}"
              + (f"  n: {o['n_maps']}" if o["shapes"] > 1 and "n_maps" in o else ""))
json.dump(out, open(os.path.join(HERE, "exact", "ixitic_pieces.json"), "w"), indent=1, default=int)


def bordering(P, m=200, r=2e-3, rng=np.random.default_rng(3)):
    """the volumes met in small balls about points of a piece."""
    cnt = Counter()
    for x in P[rng.choice(len(P), min(m, len(P)), replace=False)]:
        for _ in range(12):
            d = rng.normal(size=4); d -= (d @ x) * x
            y = x + r * d / np.linalg.norm(d)
            v = vol_at(y / np.linalg.norm(y))
            if v is not None:
                cnt[v] += 1
    return cnt


if __name__ == "__main__":
    vname = {v: ident.get(vol["key"], vol["key"]) for v, vol in enumerate(X["volumes"])}
    for sid, o in out["shapes"].items():
        if o["dim"] == "wall" and o["shapes"] > 1:
            pcs = pieces(wparts[sid], 2e-3)
            for n_, P in enumerate(pcs):
                b = bordering(P)
                print(f"{sid} piece {n_}: borders", {f"{vname[v]}[{v}]": c for v, c in b.most_common()})
