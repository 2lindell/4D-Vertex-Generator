"""Uniform and scaliform seeds of the duo maps' shapes (DOMAIN_VIEWER_GUIDE.md: "Uniform and scaliform seeds").

A map's markers already sit at the Wythoffian points of its chamber (equal beta on the faces a place does not lie on),
the same points on every map of a polygon pair, so on every edge of the chamber the line's duoprism has equal edges.
This adds, for each shape, a point of its own locus where all its edges are equal, where there is one:

  * the unknowns: the seed's angles th, ps (those of a wall or line held at their mirror) and r2^2 (0 < r2^2 < 1);
  * the equations: every edge orbit of the shape's hull (read at the shape's own seed, vertices followed as g x) the
    same length; the hull's combinatorics depend on the angles only, so the locus is the open range of the free angles;
  * least squares from the shape's seed and points around it; a solution is kept when the edges agree to 1e-10, the
    angles stay inside their range, and the classifier reads the shape's key there;
  * uniform when moreover every face is regular and every cell's vertices are alike, else scaliform.

Markers: each pair's duoprism group (dippic, Wythoffian) is its main symmetry: the uniform point of each of its shapes
is that shape's marker, and every map of the pair on the same chamber moves the marker of the same place there
("moves", applied by build_page.py; each read again to give its map's shape).

    python uniform.py [map name ...]     # writes maps/<group>_uniform.json (read by a4_atlas/build_page.add_uniform)
"""
from __future__ import annotations

import glob
import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "src")]
import duomap as D                                          # noqa: E402
import families as F                                        # noqa: E402
from uniform_seeds import _fingerprints                      # noqa: E402
from four_d_vertex_generator.off import compute_convex_hull  # noqa: E402

TET = 0.47 * np.array([[1, 0, -1 / np.sqrt(2)], [-1, 0, -1 / np.sqrt(2)], [0, 1, 1 / np.sqrt(2)],
                       [0, -1, 1 / np.sqrt(2)]]) / np.sqrt(1.5)


def x_of(th, ps, t):
    r1, r2 = np.sqrt(1 - t), np.sqrt(t)
    return np.array([r1 * np.cos(2 * np.pi * th), r1 * np.sin(2 * np.pi * th),
                     r2 * np.cos(2 * np.pi * ps), r2 * np.sin(2 * np.pi * ps)])


def solve(G, E, t, ch, rng, gd):
    (m1, w1), (m2, w2) = ch
    x0 = np.array([float(v) for v in t["seed"].split(",")])
    th0 = (np.arctan2(x0[1], x0[0]) / (2 * np.pi) - m1) % 1 + m1
    ps0 = (np.arctan2(x0[3], x0[2]) / (2 * np.pi) - m2) % 1 + m2
    if th0 > m1 + w1 + 1e-9:
        th0 -= 1
    if ps0 > m2 + w2 + 1e-9:
        ps0 -= 1
    t0 = x0[2] ** 2 + x0[3] ** 2
    free_th = m1 + 1e-9 < th0 < m1 + w1 - 1e-9          # (else held at its mirror)
    free_ps = m2 + 1e-9 < ps0 < m2 + w2 - 1e-9

    def unpack(u):
        k = 0
        th, ps = th0, ps0
        if free_th:
            th = u[k]
            k += 1
        if free_ps:
            ps = u[k]
            k += 1
        return th, ps, u[k]

    def pack(th, ps, tt):
        return np.array(([th] if free_th else []) + ([ps] if free_ps else []) + [tt])

    P = E @ x0
    _, rep = np.unique(np.round(P, 8), axis=0, return_index=True)
    faces, cells = compute_convex_hull(P[rep])
    edges = sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:] + f[:1])})
    cellv = [sorted({v for fi in c for v in faces[fi]}) for c in cells]
    verts = lambda u: E[rep] @ x_of(*unpack(u))             # noqa: E731

    def near(sc):
        th, ps, tt = th0, ps0, t0
        if free_th:
            th = np.clip(th + rng.normal(0, sc * w1), m1 + 1e-6, m1 + w1 - 1e-6)
        if free_ps:
            ps = np.clip(ps + rng.normal(0, sc * w2), m2 + 1e-6, m2 + w2 - 1e-6)
        tt = np.clip(tt + rng.normal(0, sc), 0.02, 0.98)
        return pack(th, ps, tt)
    Vr = [verts(near(1e-3)) for _ in range(2)]
    e_reps = _fingerprints(edges, Vr, 7)
    if len(e_reps) < 2:                                    # (one edge class: every point has equal edges)
        e_reps = e_reps * 2

    def residual(u):
        V = verts(u)
        L = np.array([np.linalg.norm(V[i] - V[j]) for i, j in e_reps])
        return L / L.mean() - 1
    lo = ([m1] if free_th else []) + ([m2] if free_ps else []) + [1e-6]
    hi = ([m1 + w1] if free_th else []) + ([m2 + w2] if free_ps else []) + [1 - 1e-6]
    starts = [pack(th0, ps0, t0)] + [near(sc) for sc in (0.1, 0.3, 0.6) for _ in range(4)] + \
        [pack(th0, ps0, tt) for tt in (0.1, 0.3, 0.7, 0.9)]
    sols = []
    for st in starts:
        try:
            o = least_squares(residual, st, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=800)
        except Exception:  # noqa: BLE001
            continue
        if np.abs(o.fun).max() > 1e-10:
            continue
        th, ps, tt = unpack(o.x)                 # (on the place's edge too, where the classifier reads the shape)
        if not 1e-6 < tt < 1 - 1e-6:
            continue
        x = x_of(th, ps, tt)
        if any(np.linalg.norm(E @ x - s["x"], axis=1).min() < 1e-7 for s in sols):
            continue
        info = gd.describe(x)
        if info is None or info["key"][:12] != t["key"][:12]:
            continue
        fam = np.linalg.matrix_rank(o.jac, tol=1e-6) < len(o.x)
        sols.append({"x": x, "family": bool(fam), "u": (th, ps, tt)})
    # (a curve of equal-edge points: one shown, the one nearest the shape's own seed)
    if any(s["family"] for s in sols):
        sols = [min(sols, key=lambda s: np.linalg.norm(np.subtract(s["u"], (th0, ps0, t0))))]
        sols[0]["family"] = True
    out = []
    for s in sols:
        V = E[rep] @ s["x"]
        uni = all(np.ptp(np.linalg.norm(V[list(f)] - V[list(f)].mean(0), axis=1)) < 1e-7 for f in faces)
        if uni:
            for c in cellv:
                Q = V[list(c)]
                Dm = np.sort(np.linalg.norm(Q[:, None] - Q[None], axis=2), axis=1)
                if np.ptp(Dm, axis=0).max() > 1e-7 or np.ptp(np.linalg.norm(Q - Q.mean(0), axis=1)) > 1e-7:
                    uni = False
                    break
        out.append({**s, "kind": "uniform" if uni else "scaliform"})
    return out


def chart(u, ch):
    (m1, w1), (m2, w2) = ch
    th, ps, tt = u
    a, c = (th - m1) / w1, (ps - m2) / w2
    return (1 - tt) * ((1 - a) * TET[0] + a * TET[1]) + tt * ((1 - c) * TET[2] + c * TET[3])


def betas(u, ch):
    """distances to the faces opposite c1, c1', c2, c2' (th = m1 + w1, th = m1, ps = m2 + w2, ps = m2), sum 1."""
    (m1, w1), (m2, w2) = ch
    th, ps, tt = u
    r1, r2 = np.sqrt(1 - tt), np.sqrt(tt)
    b = np.array([r1 * np.sin(2 * np.pi * (m1 + w1 - th)), r1 * np.sin(2 * np.pi * (th - m1)),
                  r2 * np.sin(2 * np.pi * (m2 + w2 - ps)), r2 * np.sin(2 * np.pi * (ps - m2))])
    b = np.where(np.abs(b) < 1e-12, 0, b)
    return b / b.sum()


def load():
    fam = json.load(open(os.path.join(HERE, "families.json")))
    G_of = {(f["kind"], f["p"], f["q"], g["key"], tuple(g["params"])): g for f in fam for g in f["groups"]}
    maps = {}
    for path in sorted(glob.glob(os.path.join(HERE, "maps", "*_map.json"))):
        m = json.load(open(path))
        du = m["duo"]
        G = F.closure(D.parse(G_of[(du["kind"], du["p"], du["q"], du["key"], tuple(du["params"]))]["gens"]))
        maps[m["group"]] = (path, m, D.group_of(G), G)
    return maps


def run(names=None):
    """Each pair's main symmetry is its duoprism group (dippic: Wythoffian, the family's base). Its uniform points
    are the shapes' seeds there, and every map of the pair drawn on the same chamber puts the marker of the same
    place there too (read again: it must read that map's shape). Each map then adds its own shapes' uniform and
    scaliform points."""
    rng = np.random.default_rng(0)
    maps = load()
    total = {"uniform": 0, "scaliform": 0, "moved": 0}
    found = {}
    for g, (path, m, gd, G) in maps.items():
        if names and g not in names and not any(n.split("_")[1:3] == g.split("_")[1:3] for n in names):
            continue
        du = m["duo"]
        ch = [(float(Fr(a)), float(Fr(b))) for a, b in du["chamber"]]
        seeds, none = [], []
        for t in m["types"]:
            if t["dim"] not in ("region", "wall", "line"):
                continue
            sols = solve(G, gd.Ef, t, ch, rng, gd)
            if not sols:
                none.append(t["id"])
            for s in sols:
                b = betas(s["u"], ch)
                seeds.append({"id": t["id"], "kind": s["kind"], "family": s["family"],
                              "beta": "(" + ", ".join(f"{v:.4f}" for v in b) + ")",
                              "seed": ", ".join(f"{v:.12f}" for v in s["x"]),
                              "q": [round(float(v), 6) for v in chart(s["u"], ch)], "u": list(s["u"])})
                total[s["kind"]] += 1
        found[g] = (seeds, none)
    # the main symmetry's points, by place (an example's chart point), for each pair
    main = {}
    for g, (seeds, none) in found.items():
        m = maps[g][1]
        du = m["duo"]
        if not (du["kind"] == "duoprism" and du["bowers"] == "dippic"):
            continue
        for e in m["examples"]:
            mine = [s for s in seeds if s["id"] == e["id"] and s["kind"] == "uniform"]
            if mine:
                s = min(mine, key=lambda s: np.abs(np.subtract(e["q"], s["q"])).max())
                main.setdefault((du["p"], du["q"], json.dumps(du["chamber"])), {})[tuple(e["q"])] = s
    for g, (seeds, none) in found.items():
        path, m, gd, G = maps[g]
        du = m["duo"]
        ch = [(float(Fr(a)), float(Fr(b))) for a, b in du["chamber"]]
        pts = main.get((du["p"], du["q"], json.dumps(du["chamber"])), {})
        keys = {t["id"]: t["key"] for t in m["types"]}
        moves = []
        for e in m["examples"]:
            s = pts.get(tuple(e["q"]))
            if s is None or np.abs(np.subtract(e["q"], s["q"])).max() < 1e-6:
                continue
            x = x_of(*s["u"])
            info = gd.describe(x)
            if info is None or info["key"][:12] != keys[e["id"]][:12]:
                continue                           # (that point reads another shape here: keep the marker)
            moves.append({"id": e["id"], "from": e["q"], "q": s["q"], "beta": s["beta"], "seed": s["seed"]})
            total["moved"] += 1
        json.dump({"group": g, "seeds": [{k: v for k, v in s.items() if k != "u"} for s in seeds], "moves": moves, "none": none, "skipped": {}},
                  open(path.replace("_map.json", "_uniform.json"), "w"), indent=1)
        print(g, [(s["id"], s["kind"]) for s in seeds], len(moves), "moved", flush=True)
    print(total)


if __name__ == "__main__":
    run(sys.argv[1:])
