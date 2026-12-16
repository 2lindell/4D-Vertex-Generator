"""Uniform and scaliform seeds for every shape of the domain viewers' maps, where the shape has one.

A seed's orbit is vertex-transitive by construction, so its polytope is scaliform when all its edges are equal, and
uniform when moreover every face is regular and every cell is a uniform polyhedron. For each shape of a map (a region,
wall, line or point) this looks for a point of the shape's own locus where all edges are equal:

  * the unknowns are the seed's beta (those on the shape's mirrors held at 0);
  * the equations: every edge orbit of the shape's polytope the same length, and, to keep the point on the shape's
    locus (a wall, line or point that is no mirror: where cells or faces merge), every face of the shape's polytope
    flat (its points of rank 2) and every cell flat (rank 3), the vertices followed as images g x of the seed under the
    same group elements g;
  * solved by least squares from the shape's own seed and from points around it;
  * a solution is kept when the equations hold to 1e-10 and the family's own classifier reads the shape there (the
    same key), and it is uniform when each face's vertices lie on a circle about its centre and each cell's vertices
    all see the cell alike (the same distances to the cell's other vertices) and lie on a sphere.

The result per map is written to <atlas>/<prefix>_uniform_<group>.json: {"seeds": [{id, kind (uniform|scaliform),
family (true where the equal-edge points form a curve or more: one shown), beta, seed, q}], "none": [ids searched,
none found], "skipped": {...}}; the viewer adds these to its example seeds (a4_atlas/build_page.py).

    python uniform_seeds.py f4 [group ...]        (families: a4, b4d4, f4, h4, prism)
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from four_d_vertex_generator.off import compute_convex_hull  # noqa: E402

# family -> (atlas dir, map module, map prefix, group dir, group env var, {map group: group SUB})
FAMILIES = {
    "a4": ("a4_atlas", "a4_map", "a4_map", "decaic_atlas", "DECAIC_SUB",
           {"pennic": "pen", "kipennic": "kipen", "decaic": "full", "kidecaic": "ki", "iodecaic": "io"}),
    "b4d4": ("b4d4_atlas", "b4d4_map", "b4d4_map", "tessic_atlas", "TESSIC_SUB",
             {"tessic": "full", "kitessic": "ki", "tessipyritic": "pyr", "demitessic": "demi",
              "kidemitessic": "kidemi"}),
    "f4": ("f4_atlas", "f4_map", "f4_map", "contic_atlas", "CONTIC_SUB",
           {"icoic": "ico", "kiicoic": "kiico", "contic": "full", "kicontic": "ki", "iocontic": "io",
            "icopyritic": "icp", "toxitic": "tox", "oxitic": "ox"}),
    "h4": ("h4_atlas", "h4_map", "h4_map", "hyic_atlas", "HYIC_SUB", {"hyic": "full", "kihyic": "ki"}),
}
NDIM = {"region": 3, "wall": 2, "line": 1, "point": 0}
# (the polyhedral prism maps: symmap's single-sheet maps, prism_atlas/exact/<name>_map.json; their flat shapes are
#  polyhedra, not searched)
PRISMS = ["dopic", "prodopic", "kidopic", "cupic", "procupic", "kicupic", "pyripic", "pyrapic", "tepic", "protepic",
          "kitepic", "tetappic", "protetapic", "kitetapic"]


# ---------------------------------------------------------------- the worker (runs in the group's directory)

def _elements(G):
    if hasattr(G, "ELEMENTS"):
        return np.asarray(G.ELEMENTS, float), lambda b: np.asarray(G.x4(b), float)
    # (decaic: signed permutations of 5 coordinates on the plane sum x = 0)
    B = np.asarray(G.BASIS, float)
    E = []
    for s, p in G.ELEM:
        M5 = np.zeros((5, 5))
        M5[np.arange(5), p] = 1
        E.append(B @ (s * M5) @ B.T)
    return np.array(E), lambda b: B @ np.asarray(G.x5(b), float)


def _fingerprints(items, coords, nd):
    """Classes of items (index tuples) that agree at every one of the random point sets `coords` (their sorted
    pairwise distances): the orbits of the group on them, almost surely."""
    cls = {}
    for it in items:
        key = []
        for V in coords:
            P = V[list(it)]
            d = np.sort(np.linalg.norm(P[:, None] - P[None], axis=2)[np.triu_indices(len(it), 1)])
            key.append(tuple(np.round(d, nd)))
        cls.setdefault(tuple(key), it)
    return list(cls.values())


def solve_type(G, E, xmap, t, rng):
    b0 = np.asarray(t["beta0"], float)
    zero = [k for k in t["mirrors"] if abs(b0[k]) < 1e-9]       # (a corner lists all its mirrors)
    free = [k for k in range(4) if k not in zero]
    x0 = xmap(b0)
    x0 = x0 / np.linalg.norm(x0)
    P = np.einsum("kij,j->ki", E, x0)
    _, first, inv = np.unique(np.round(P, 8), axis=0, return_index=True, return_inverse=True)
    rep = first                                    # (vertex v = E[rep[v]] x)
    V0 = P[rep]
    faces, cells = compute_convex_hull(V0)
    edges = sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:] + f[:1])})
    cellv = [sorted({v for fi in c for v in faces[fi]}) for c in cells]

    def verts(x):
        return np.einsum("kij,j->ki", E[rep], x)

    # (orbit representatives, by their shape at two random points of the locus)
    def rand_b():
        b = b0.copy()
        b[free] = b0[free] * np.exp(rng.normal(0, 0.3, len(free))) + 0.05 * rng.random(len(free))
        b[zero] = 0
        return b / b.sum()
    Vr = [verts(xmap(rand_b())) for _ in range(2)]
    e_reps = _fingerprints(edges, Vr, 7)
    f_reps = _fingerprints([tuple(f) for f in faces if len(f) > 3], Vr, 7)
    c_reps = _fingerprints([tuple(c) for c in cellv if len(c) > 4], Vr, 6)

    def residual(bf):
        b = np.zeros(4)
        b[free] = bf
        x = xmap(b)
        x = x / np.linalg.norm(x)
        V = verts(x)
        L = np.array([np.linalg.norm(V[i] - V[j]) for i, j in e_reps])
        s = L.mean()
        r = list(L / s - 1)
        for f in f_reps:
            Q = V[list(f)]
            r.append(np.linalg.svd(Q - Q.mean(0), compute_uv=False)[2] / s)
        for c in c_reps:
            Q = V[list(c)]
            r.append(np.linalg.svd(Q - Q.mean(0), compute_uv=False)[3] / s)
        r.append(b.sum() - 1)          # (the scale: beta summing to 1)
        return np.array(r)

    if not free:
        starts = [np.array([])]
    else:
        import itertools
        starts = [b0[free]] + [rand_b()[free] for _ in range(12)]
        # (and the boundary points: some free betas 0, the rest equal)
        for r in range(len(free)):
            for S in itertools.combinations(range(len(free)), r):
                st = np.ones(len(free))
                st[list(S)] = 0
                starts.append(st / st.sum())
    sols = []

    def add(bf):
        bf = np.where(np.abs(bf) < 1e-7, 0.0, bf)
        if (bf < 0).any() or np.abs(residual(bf)).max() > 1e-10:
            return
        b = np.zeros(4)
        b[free] = bf
        b = b / b.sum()
        if any(np.abs(b - s["b"]).max() < 1e-7 for s in sols):
            return
        fam = False
        if len(free) > 0:
            J = least_squares(residual, bf, max_nfev=1).jac
            fam = np.linalg.matrix_rank(J, tol=1e-6) < len(free)
        sols.append({"b": b, "family": bool(fam)})

    for st in starts:
        if len(free) == 0:
            add(st)
            continue
        for kw in ({}, {"bounds": (0, np.inf)}):
            try:
                o = least_squares(residual, np.maximum(st, 0) if kw else st, xtol=1e-15, ftol=1e-15, gtol=1e-15,
                                  max_nfev=600, **kw)
            except Exception:  # noqa: BLE001
                continue
            if np.abs(o.fun).max() < 1e-9:
                add(o.x)
    out = []
    for s in sols:
        b = s["b"]
        try:
            key = G.label(b)[1]
        except Exception:  # noqa: BLE001
            continue
        if key != t["key"]:
            continue
        x = xmap(b)
        x = x / np.linalg.norm(x)
        V = verts(x)
        regular = all(np.ptp(np.linalg.norm(V[list(f)] - V[list(f)].mean(0), axis=1)) < 1e-7 for f in faces)
        uni = regular
        if uni:
            for c in _fingerprints([tuple(c) for c in cellv], Vr, 6):
                Q = V[list(c)]
                D = np.sort(np.linalg.norm(Q[:, None] - Q[None], axis=2), axis=1)
                if np.ptp(D, axis=0).max() > 1e-7 or np.ptp(np.linalg.norm(Q - Q.mean(0), axis=1)) > 1e-7:
                    uni = False
                    break
        out.append({"beta": [float(v) for v in b], "kind": "uniform" if uni else "scaliform",
                    "family": s["family"]})
    return out, {"edges": len(e_reps), "faces": len(f_reps), "cells": len(c_reps), "verts": len(rep)}


class _SymmapGroup:
    """symmap's Group as the solver wants it: label(b) -> (signature, key)."""

    def __init__(self, G):
        self.G = G

    def label(self, b):
        i = self.G.describe(b)
        if i is None:
            raise ValueError("no reading")
        return i["signature"], i["key"]


def run_prism(names=None):
    sys.path[:0] = [HERE, os.path.join(HERE, "a4_atlas")]
    from symmap import definition
    from symmap.single import Chart
    rng = np.random.default_rng(0)
    for name in PRISMS:
        if names and name not in names:
            continue
        path = os.path.join(HERE, "prism_atlas", "exact", f"{name}_map.json")
        if not os.path.exists(path):
            continue
        S = definition.load(name)
        G = S.group()
        M = np.asarray(S.M, float)
        Qs = np.asarray(S.seed_basis, float) if S.seed_basis is not None else np.eye(4)
        chart = Chart(G.Wf)
        D = json.load(open(path))
        seeds, none, skipped = [], [], {}
        print(f"prism {name}: {len(D['types'])} shapes", flush=True)
        for t in D["types"]:
            if NDIM.get(t.get("dim")) is None:
                skipped[t["id"]] = f"{t.get('dim')} (a polyhedron)"
                continue
            x = np.array([float(v) for v in t["seed"].split(",")])
            b = np.linalg.solve(G.Wf, Qs.T @ x)
            job = {"id": t["id"], "key": t["key"], "beta0": list(b / b.sum()), "mirrors": t.get("mirrors") or []}
            t0 = time.time()
            try:
                sols, info = solve_type(_SymmapGroup(G), G.Ef, G.x, job, rng)
            except Exception as e:  # noqa: BLE001
                skipped[t["id"]] = f"{type(e).__name__}: {e}"
                print(f"  {t['id']}: error {e}", flush=True)
                continue
            if not sols:
                none.append(t["id"])
            for so in sols:
                bb = np.array(so["beta"])
                xx = Qs @ G.x(bb)
                v = M @ bb
                seeds.append({"id": t["id"], "kind": so["kind"], "family": so["family"],
                              "beta": "(" + ", ".join(f"{u:.4f}" for u in v / v.sum()) + ")",
                              "seed": ", ".join(f"{u:.12f}" for u in xx / np.linalg.norm(xx)),
                              "q": [round(float(u), 6) for u in chart(bb)]})
            print(f"  {t['id']}: {[(so['kind'], so['family']) for so in sols]} {info} {time.time() - t0:.1f}s",
                  flush=True)
        out = os.path.join(HERE, "prism_atlas", "exact", f"{name}_uniform.json")
        json.dump({"group": name, "seeds": seeds, "none": none, "skipped": skipped}, open(out, "w"), indent=1)
        print(f"  -> {os.path.relpath(out, HERE)}: {len(seeds)} seeds, {len(none)} shapes without", flush=True)


def worker():
    sys.path.insert(0, os.getcwd())
    import group as G  # noqa: PLC0415  (this directory's group.py, under the family's SUB)
    E, xmap = _elements(G)
    jobs = json.loads(sys.stdin.read())
    rng = np.random.default_rng(0)
    for t in jobs:
        t0 = time.time()
        try:
            sols, info = solve_type(G, E, xmap, t, rng)
            r = {"id": t["id"], "sols": sols, "info": info}
        except Exception as e:  # noqa: BLE001
            r = {"id": t["id"], "error": f"{type(e).__name__}: {e}"}
        r["s"] = round(time.time() - t0, 1)
        print(json.dumps(r), flush=True)


# ---------------------------------------------------------------- the driver

def run(fam, groups=None):
    adir, mod, prefix, gdir, env, subs = FAMILIES[fam]
    sys.path.insert(0, os.path.join(HERE, adir))
    M = importlib.import_module(mod)
    for g, sub in subs.items():
        if groups and g not in groups:
            continue
        if mod == "b4d4_map":                       # (B4 and D4: a chart object per family, a4_map's beta text)
            chart, beta_text = M.Chart("d4" if "demi" in g else "b4"), M.M.beta_text
        else:
            chart, beta_text = M.chart, M.beta_text
        path = os.path.join(HERE, adir, f"{prefix}_{g}.json")
        if not os.path.exists(path):
            continue
        D = json.load(open(path))
        jobs, skipped = [], {}
        for t in D["types"]:
            n = NDIM.get(t.get("dim"))
            if n is None or not t.get("seed") or not t.get("key"):
                skipped[t["id"]] = "no seed or key"
                continue
            x = np.array([float(v) for v in t["seed"].split(",")])
            b = np.linalg.solve(M.RI, x)
            jobs.append({"id": t["id"], "key": t["key"], "beta0": list(b / b.sum()), "mirrors": t.get("mirrors") or []})
        print(f"{fam} {g}: {len(jobs)} shapes", flush=True)
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker"], cwd=os.path.join(HERE, gdir),
                             env={**os.environ, env: sub}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        p.stdin.write(json.dumps(jobs))
        p.stdin.close()
        seeds, none = [], []
        for line in p.stdout:
            r = json.loads(line)
            if "error" in r:
                skipped[r["id"]] = r["error"]
                print(f"  {r['id']}: error {r['error']}", flush=True)
                continue
            if not r["sols"]:
                none.append(r["id"])
            for s in r["sols"]:
                b = np.array(s["beta"])
                seeds.append({"id": r["id"], "kind": s["kind"], "family": s["family"], "beta": beta_text(b),
                              "seed": M.seed_text(b), "q": [round(float(v), 6) for v in chart(b)]})
            print(f"  {r['id']}: {[(s['kind'], s['family'], beta_text(np.array(s['beta']))) for s in r['sols']]}"
                  f" {r['info']} {r['s']}s", flush=True)
        p.wait()
        out = os.path.join(HERE, adir, f"{prefix}_uniform_{g}.json")
        json.dump({"group": g, "seeds": seeds, "none": none, "skipped": skipped}, open(out, "w"), indent=1)
        print(f"  -> {os.path.relpath(out, HERE)}: {len(seeds)} seeds, {len(none)} shapes without, "
              f"{len(skipped)} skipped", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    elif sys.argv[1] == "prism":
        run_prism(sys.argv[2:])
    else:
        run(sys.argv[1], sys.argv[2:])
