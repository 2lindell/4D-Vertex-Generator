"""The viewer map of a symmetry on glued sheets (viewer = "sheets": ixitic), from symmap.sphere's results, in the
layout ../a4_atlas/build_page.py reads (<out_dir>/<name>_map.json).

  * the domain as it lies on the 3-sphere: sheet i is the H4 chamber C read under g_i^-1 (ixitic) g_i, its point b
    the real point g_i X b. Across a glued mirror k the neighbour of a chamber h C is h r_k C, which holds the same
    ixitic orbits as the glued sheet (g_i r_k lies in ixitic g_j), so walking a spanning tree of the glue graph from
    one sheet puts the ten sheets side by side as real chambers h_i C (h_i in ixitic g_i): one connected domain of ten
    tetrahedra, drawn in the gnomonic chart at its centre (mirrors and great spheres flat). The tree's mirrors are
    inside the domain; the other glued mirrors are its outer faces, glued in pairs (each named with its partner);
  * walls: every wall face sphere found, meshed inside its exact loop (a4_faces.tri_face) and placed by its sheet's
    h_i; a wall on a mirror inside the domain is drawn once; shells: the wall faces with the region on one side;
  * lines: the arcs reading a line shape; points: the map points reading a point shape; edges: arcs where two walls
    meet with no named line there;
  * types: each shape's id from the atlas (the list's name, else its number), its name from the community list (else
    the suggested name, pages/ixitic_suggested.json); described by ixitic acting on the real seed (polytope.Group:
    the same keys as the sheets' readings);
  * seeds: a region's deepest sample in each of its volumes, a wall's at its largest face's deepest point, a line's at
    an arc's middle, a point at itself: each read again on its sheet, and it must read its shape. The seed printed is
    the real point in the generator's ixitic basis (icosian form).

    python -m symmap ixitic view
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict, deque

import numpy as np
import sympy as sp

from .definition import RESEARCH

A4 = os.path.join(RESEARCH, "a4_atlas")
HY = os.path.join(RESEARCH, "hyic_atlas")
for p_ in (A4, os.path.join(RESEARCH, "pages")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

DIGITS = 6
SUB = "₁₂₃₄"


def r(v):
    return [round(float(t), DIGITS) for t in v]


def _h4():
    """group.py's chamber map X, the mirrors' reflections, the ten coset representatives and ixitic's elements."""
    if HY not in sys.path:
        sys.path.insert(0, HY)
    os.environ.setdefault("HYIC_SUB", "full")
    import group as H
    E = np.load(os.path.join(HY, ".elements_ixitic.npy"))
    return H, E


def embed(sigma, REFL, C, E, X):
    """h_i for each sheet: a spanning tree of the glue graph walked from the root giving the most compact domain.
    -> (h, tree edges {(i, k)}, root)."""
    n = len(C)
    best = None
    for root in range(n):
        h = {root: C[root]}
        tree = set()
        q = deque([root])
        while q:
            i = q.popleft()
            for k in range(4):
                j = sigma[k][i]
                if j not in h:
                    h[j] = h[i] @ REFL[k]
                    tree |= {(i, k), (j, k)}
                    q.append(j)
        cen = np.array([h[i] @ X @ np.ones(4) for i in range(n)])
        cen /= np.linalg.norm(cen, axis=1)[:, None]
        c = cen.sum(0) / np.linalg.norm(cen.sum(0))
        spread = np.arccos(np.clip(cen @ c, -1, 1)).max()
        if best is None or spread < best[0]:
            best = (spread, h, tree, root)
    _, h, tree, root = best
    for i in range(n):                                  # (h_i in ixitic g_i: h_i g_i^-1 is an element of ixitic)
        t = h[i] @ C[i].T
        if np.abs(E - t).reshape(len(E), -1).max(1).min() > 1e-9:
            raise ValueError(f"sheet {i} placed outside its coset")
    return h, tree, root


class Chart:
    """The gnomonic chart at the domain's centre (the normalised sum of its chambers' corner directions)."""

    def __init__(self, P, size=0.47):
        U = P / np.linalg.norm(P, axis=1)[:, None]
        c = U.sum(0)
        c /= np.linalg.norm(c)
        B_ = np.linalg.svd(np.outer(c, c))[0][:, 1:].T          # (three directions orthogonal to c)
        self.c, self.F = c, B_
        Q = np.array([self.F @ (u / (u @ c)) for u in U])
        pc = Q - Q.mean(0)                                      # (the domain's long axis up)
        ax = np.linalg.svd(pc, full_matrices=False)[2]
        self.F = ax[[1, 2, 0]] @ self.F
        Q = np.array([self.F @ (u / (u @ c)) for u in U])
        self.mid = (Q.max(0) + Q.min(0)) / 2
        self.s = size / np.abs(Q - self.mid).max()

    def __call__(self, x):
        x = np.asarray(x, float)
        return self.s * (self.F @ (x / (x @ self.c)) - self.mid)


def untangle(L, short=12):
    """A face's loop with the little overlaps at its cusps cut out: where two arcs leave a corner tangent to each other,
    their sampled polylines can cross by rounding near the tip (the loop crosses itself in every flattening, and the
    face does not mesh). Where two segments cross and the loop between them is short, that stretch is replaced by the
    crossing point (found in the loop's own best plane)."""
    L = np.asarray(L, float)
    for _ in range(50):
        n = len(L)
        c = L.mean(0)
        e = np.linalg.svd(L - c, full_matrices=False)[2][:2]
        Q = (L - c) @ e.T
        hit = None
        for a in range(n):
            p, q = Q[a], Q[(a + 1) % n]
            for b in range(a + 2, n):
                if a == 0 and b == n - 1:
                    continue
                r_, s_ = Q[b], Q[(b + 1) % n]
                M = np.c_[q - p, r_ - s_]
                if abs(np.linalg.det(M)) < 1e-18:
                    continue
                t, u = np.linalg.solve(M, r_ - p)
                if 0 < t < 1 and 0 < u < 1:
                    hit = (a, b, t)
                    break
            if hit:
                break
        if not hit:
            return L
        a, b, t = hit
        X_ = L[a] + t * (L[(a + 1) % n] - L[a])
        inner = b - a                                   # (points a+1..b: between the two segments)
        if inner <= short:
            L = np.vstack([L[:a + 1], X_[None], L[b + 1:]])
        elif n - inner <= short:                        # (the other way round, through the loop's start)
            L = np.vstack([X_[None], L[a + 1:b + 1]])
        else:
            return L
    return L


def _overlays(H, E, h, chart, n_sheets, centre, res=46):
    """Two drawings the page can switch on: the ten H4 chambers (each sheet's edges, labelled), and the cut that
    halves the domain. Ixoic's extra rotation n carries the domain onto itself (x -> tau x: n x folded into the H4
    chamber C by the mirrors, the fold g naming its ixitic coset j, so tau x = h_j g^-1 n x); keeping the points of
    the domain nearer its centre than their copy keeps each polychoron once and loses none. The cut, where
    x . c = (tau x) . c, is flat in the chart piece by piece (a great sphere where tau is one map); it is drawn from a
    grid by marching tetrahedra."""
    from scipy.spatial import cKDTree
    O = H._cached("ixoic", lambda: H._closure(H._ixitic_generators("ixoic")))
    tE = cKDTree(E.reshape(len(E), -1))
    n = next(o for o in O if tE.query(o.reshape(-1))[0] > 1e-9)
    Hf = H._cached("full", lambda: H._closure(H.REFL))
    C = H.sheet_cosets()
    coset = np.full(len(Hf), -1)
    for j, g in enumerate(C):
        d, _ = tE.query((Hf @ g.T).reshape(len(Hf), -1))
        coset[d < 1e-9] = j
    tH = cKDTree(Hf.reshape(len(Hf), -1))
    U = H.UNIT

    def tau(x):
        y = x @ n.T
        g = np.repeat(np.eye(4)[None], len(y), 0)
        for _ in range(200):
            B = y @ U.T
            neg = B < -1e-12
            if not neg.any():
                break
            k = np.where(neg.any(1), neg.argmax(1), -1)
            for m in range(4):
                s_ = k == m
                if s_.any():
                    y[s_] -= 2 * (y[s_] @ U[m])[:, None] * U[m]
                    g[s_] = g[s_] @ H.REFL[m]
        j = coset[tH.query(g.reshape(len(g), -1))[1]]
        return np.einsum("nij,nj->ni", np.array([h[t] for t in j]), y)

    # (the chart inverted: chart y -> the point of the sphere)
    def unchart(Y):
        u = Y / chart.s + chart.mid
        x = chart.c + u @ chart.F
        return x / np.linalg.norm(x, axis=1)[:, None]
    inv = [np.linalg.inv(h[i]) for i in range(n_sheets)]

    def inside(x):
        return np.any([((x @ inv[i].T) @ U.T >= -1e-9).all(1) for i in range(n_sheets)], 0)
    corners = np.array([chart(h[i] @ H.X @ e) for i in range(n_sheets) for e in np.eye(4)])
    lo, hi = corners.min(0) - 1e-3, corners.max(0) + 1e-3
    ax = [np.linspace(lo[a], hi[a], res) for a in range(3)]
    Y = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    x = unchart(Y)
    ins = inside(x)
    val = np.full(len(x), np.nan)
    c = centre / np.linalg.norm(centre)
    tx = tau(x[ins])
    val[ins] = x[ins] @ c - (tx / np.linalg.norm(tx, axis=1)[:, None]) @ c
    val = val.reshape(res, res, res)
    Yg = Y.reshape(res, res, res, 3)
    KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
    off = np.array([[a, b, c_] for a in (0, 1) for b in (0, 1) for c_ in (0, 1)])
    verts, tris = [], []

    def cut(p, q, a, b):
        t = a / (a - b)
        return p + t * (q - p)
    for I in range(res - 1):
        for J in range(res - 1):
            for K in range(res - 1):
                cv = val[I:I + 2, J:J + 2, K:K + 2].reshape(-1)
                if np.isnan(cv).any() or (cv > 0).all() or (cv < 0).all():
                    continue
                cp = np.array([Yg[I + o[0], J + o[1], K + o[2]] for o in off])
                for tet in KUHN:
                    v4, p4 = cv[list(tet)], cp[list(tet)]
                    pos = [m for m in range(4) if v4[m] > 0]
                    neg = [m for m in range(4) if v4[m] <= 0]
                    if not pos or not neg:
                        continue
                    pts = [cut(p4[a], p4[b], v4[a], v4[b]) for a in pos for b in neg]
                    o_ = len(verts)
                    verts += [r(q) for q in pts]
                    tris += [[o_, o_ + 1, o_ + 2]] if len(pts) == 3 else [[o_, o_ + 1, o_ + 3], [o_, o_ + 3, o_ + 2]]
    # (the ten chambers: every edge of each, and its number at its centre)
    cells, text = [], []
    for i in range(n_sheets):
        P = [chart(h[i] @ H.X @ e) for e in np.eye(4)]
        cells += [[r(P[a]), r(P[b])] for a in range(4) for b in range(a + 1, 4)]
        text.append({"q": r(chart(h[i] @ H.X @ np.ones(4))), "t": f"sheet {i}"})
    return [{"id": "cells", "label": "the ten H4 chambers (sheets)", "checked": False, "lines": cells, "text": text},
            {"id": "bisector", "label": "the cut halving the domain (Ixoic's extra rotation)", "checked": False,
             "surface": {"verts": verts, "faces": tris}}]


def build(S):
    import a4_exact as AE
    import a4_faces as AF
    import exactspec
    from datapath import DP
    from symmetry_list import entries

    from .polytope import Group, domain_samples
    from .sphere import Reader, _spec, kinds
    H, E = _h4()
    sigma = [[S.glue[(i, k)][0] for i in range(len(S.sheets))] for k in range(4)]
    C = H.sheet_cosets()
    h, tree, root = embed(sigma, H.REFL, C, E, H.X)
    n = len(S.sheets)

    def real(i, b):
        return h[i] @ H.X @ np.asarray(b, float)

    corners = np.array([real(i, e) for i in range(n) for e in np.eye(4)])
    chart = Chart(corners)
    place = lambda i, b: r(chart(real(i, b)))                   # noqa: E731

    # (the generator's ixitic, icosian form: x_generator = Cq^T x, from group.py's _ixitic_generators)
    from four_d_vertex_generator.library import _reflection_chamber_roots, named_symmetry
    Rq = np.asarray(_reflection_chamber_roots("h4_icosian"), float)
    Rq = Rq / np.linalg.norm(Rq, axis=1)[:, None]
    if np.abs(Rq @ Rq.T - H.UNIT @ H.UNIT.T).max() > 1e-9:
        Rq = Rq[::-1]
    Cq = H.UNIT.T @ np.linalg.inv(Rq.T)

    def seed_text(i, b):
        x = Cq.T @ real(i, b)
        return ", ".join(f"{t:.12f}" for t in x / np.linalg.norm(x))

    def beta_text(b):
        b = np.asarray(b, float)
        return "(" + ", ".join(f"{t:.4f}" for t in b / b.sum()) + ")"

    G = Group(E, np.eye(4))                                    # (ixitic on real points)
    X = pickle.load(open(S.out("exact", "pkl"), "rb"))
    SH = X["sheets"]
    specs = {i: _spec(S, i) for i in range(n)}
    readers = {i: Reader(S, i, specs[i]) for i in range(n)}
    surfs = {i: [AE.Surf(e, nm) for nm, e in zip(specs[i].names, specs[i].exprs)] for i in range(n)}
    ARC = {i: pickle.load(open(DP(f"a4_arcs_{S.sheets[i]}.pkl"), "rb")) for i in range(n)}
    areads = json.load(open(S.out("arcs")))
    preads = json.load(open(S.out("points")))
    kind = kinds(S)
    atlas = {a["key"]: a for a in S.shapes()}
    missing = [k for k in kind if k not in atlas]
    if missing:
        raise ValueError(f"shapes on the map with no name in the atlas: {missing}")
    LIST = entries()
    SUG = json.load(open(os.path.join(RESEARCH, "pages", "ixitic_suggested.json")))
    ident = {k: atlas[k]["name"].lower() for k in kind}

    def names_of(k):
        nm = ident[k]
        if nm in LIST:
            return nm, LIST[nm].get("full", nm), True
        s = SUG["suggested"].get(nm)
        if s:
            return s["short"].lower(), s["full"], False
        return nm, nm, False
    disp = {k: names_of(k) for k in kind}
    ident = {k: d[0] for k, d in disp.items()}

    # ---------------------------------------------------------------- walls
    def inner_dup(i, fi):
        """a wall face on a tree mirror is drawn from the lower sheet only (the other sheet holds the same face)."""
        k = SH[i]["faces"][fi]["surface"]
        return k < 4 and (i, k) in tree and sigma[k][i] < i

    walls, unmeshed = defaultdict(list), []
    for (i, fi, rf, ra, rb) in X["walls"]:
        if inner_dup(i, fi):
            continue
        F = SH[i]["faces"][fi]
        k = F["surface"]
        planar = sp.Poly(specs[i].exprs[k], *exactspec.B).total_degree() == 1
        loops = [np.asarray(F["loop"], float)] + [np.asarray(q, float) for q in F.get("holes", [])]
        res = AF.tri_face(surfs[i][k], loops, planar)
        if res is None:                                 # (cusp overlaps cut out of the loop, then again)
            res = AF.tri_face(surfs[i][k], [untangle(q) for q in loops], planar)
        if res is None:                                 # (counted and named in the output; not drawn)
            unmeshed.append((i, fi, k, rf))
            continue
        V, T = res
        walls[rf].append((i, fi, np.asarray(V, float), np.asarray(T, int), (ra, rb)))
    wall_out, shells, wall_pieces = [], defaultdict(lambda: {"verts": [], "faces": [], "edges": []}), {}
    for key, parts in walls.items():
        par = list(range(len(parts)))

        def find(a):
            while par[a] != a:
                a = par[a]
            return a
        rims = [{tuple(np.round(real(i, v), 8)) for v in np.asarray(SH[i]["faces"][fi]["loop"], float)}
                for i, fi, *_ in parts]
        for a in range(len(parts)):
            for b_ in range(a):
                if len(rims[a] & rims[b_]) >= 2:
                    par[find(a)] = find(b_)
        comps = defaultdict(list)
        for a in range(len(parts)):
            comps[find(a)].append(parts[a][:2])
        wall_pieces[key] = list(comps.values())
        verts, tris, off = [], [], 0
        for i, fi, V, T, sides in parts:
            P = [place(i, v) for v in V]
            verts += P
            tris += (T + off).tolist()
            off += len(V)
            for reg in sides:
                if reg is None or reg not in ident:
                    continue
                S_ = shells[ident[reg]]
                o = len(S_["verts"])
                S_["verts"] += P
                S_["faces"] += (T + o).tolist()
        wall_out.append({"id": ident[key], "verts": verts, "faces": tris})

    # ---------------------------------------------------------------- lines, points, edges
    on_wall_surf = {i: defaultdict(set) for i in range(n)}
    for (i, fi, rf, _a, _b) in X["walls"]:
        on_wall_surf[i][SH[i]["faces"][fi]["surface"]].add(rf)
    lines_out, edges_out, line_arcs = [], [], defaultdict(list)
    seen_arcs = set()
    for i in range(n):
        segs = ARC[i]["segments"]
        for ai, k in areads[str(i)].items():
            sg = segs[int(ai)]
            pts4 = np.asarray(sg["pts"], float)
            sig_ = tuple(np.round(real(i, pts4[len(pts4) // 2]), 7))
            if sig_ in seen_arcs:                           # (an arc on a tree mirror, met from both sheets)
                continue
            seen_arcs.add(sig_)
            pts = [place(i, p) for p in pts4]
            if kind.get(k) == "line":
                lines_out.append({"id": ident[k], "pts": pts})
                line_arcs[k].append((i, sg))
            elif sum(1 for s in sg["on"] if on_wall_surf[i].get(s)) >= 2:
                edges_out.append({"pts": pts})
    points_out, point_at = [], defaultdict(list)
    seen_pts = set()
    for i in range(n):
        for pi, k in preads[str(i)].items():
            if kind.get(k) != "point":
                continue
            b = np.asarray(ARC[i]["points"][int(pi)], float)
            sig_ = tuple(np.round(real(i, b), 7))
            if sig_ in seen_pts:
                continue
            seen_pts.add(sig_)
            point_at[k].append((i, b))
            points_out.append({"id": ident[k], "q": place(i, b), "beta": beta_text(b), "seed": seed_text(i, b)})

    # ---------------------------------------------------------------- seeds
    inner = {i: list(range(4, len(specs[i].exprs))) for i in range(n)}
    fns = {i: [sp.lambdify([exactspec.B], specs[i].exprs[k], "numpy") for k in inner[i]] for i in range(n)}
    gfs = {i: [[sp.lambdify([exactspec.B], sp.diff(specs[i].exprs[k], v), "numpy") for v in exactspec.B]
               for k in inner[i]] for i in range(n)}
    piece_vol = {(i, p): v for v, vol in enumerate(X["volumes"]) for i, p in vol["pieces"]}

    def depth(i, b):
        d = b.min()
        for f, g in zip(fns[i], gfs[i]):
            gv = np.array([float(t(b)) for t in g])
            d = min(d, abs(float(f(b))) / max(np.linalg.norm(gv), 1e-12))
        return d

    region_best = defaultdict(list)                     # volume -> [(depth, sheet, b)]
    samples = domain_samples(3000, 11)
    for i in range(n):
        for b in samples:
            sig = tuple(int(np.sign(float(f(b)))) for f in fns[i])
            v = piece_vol.get((i, SH[i]["pid"].get(sig)))
            if v is not None:
                region_best[v].append((depth(i, b), i, tuple(b)))

    def check(i, b, key):
        return readers[i].read([b])[0] == key

    def seeds_of(key):
        """[(sheet, b)], one per piece."""
        out = []
        if kind[key] == "region":
            for v, vol in enumerate(X["volumes"]):
                if vol["key"] != key:
                    continue
                for _d, i, b in sorted(region_best.get(v, []), reverse=True)[:30]:
                    if check(i, np.array(b), key):
                        out.append((i, np.array(b)))
                        break
        elif kind[key] == "wall":
            for comp in wall_pieces.get(key, []):
                i, fi = max(comp, key=lambda c: len(SH[c[0]]["faces"][c[1]]["loop"]))
                out.append((i, np.asarray(SH[i]["pts"][fi], float)))
        elif kind[key] == "line":
            for i, sg in line_arcs[key]:
                P = np.asarray(sg["pts"], float)
                out.append((i, P[len(P) // 2]))
        else:
            out = list(point_at[key])
        return out

    # ---------------------------------------------------------------- types
    def wall_lines(key):
        out = set()
        for (i, fi, rf, _a, _b) in X["walls"]:
            if rf != key:
                continue
            s_ = SH[i]["faces"][fi]["surface"]
            for lk, arcs in line_arcs.items():
                if any(j == i and s_ in sg["on"] for j, sg in arcs):
                    out.add(ident[lk])
        return sorted(out)

    types, examples = [], []
    order = {"region": 0, "wall": 1, "line": 2, "point": 3}
    for key in sorted(kind, key=lambda k: (order[kind[k]], ident[k])):
        bs = seeds_of(key)
        if not bs:
            raise ValueError(f"no seed of {ident[key]} found")
        for i, b in bs:
            if not check(i, b, key):
                raise ValueError(f"a seed of {ident[key]} (sheet {i}) does not read its shape")
        i0, b0 = bs[0]
        info = G.describe(real(i0, b0), 1e-9 if kind[key] == "region" else 1e-7)
        if info is None or info["key"] != key:
            raise ValueError(f"{ident[key]}: ixitic on the real seed reads {info and info['key']}")
        nm, full, listed = disp[key]
        sides = sorted({ident[s] for (_i, _f, rf, ra, rb) in X["walls"] if rf == key for s in (ra, rb)
                        if s in ident})
        if kind[key] == "region":
            bounds = sorted({ident[w[2]] for w in X["walls"] if key in (w[3], w[4])} |
                            {ln for w in X["walls"] if key in (w[3], w[4]) for ln in wall_lines(w[2])})
            sep = []
        elif kind[key] == "wall":
            bounds, sep = wall_lines(key), sides
        elif kind[key] == "line":
            bounds = []
            sep = sorted({ident[w] for j, sg in line_arcs[key] for s in sg["on"] for w in on_wall_surf[j].get(s, ())
                          if w in ident})
        else:
            bounds, sep = [], []
        val = defaultdict(int)
        for n_, v_ in info["edges"]:
            val[v_] += n_
        ex = {"region": "the seed deepest in its volume (farthest from the mirrors and walls)",
              "wall": "the deepest point of its largest face", "line": "the middle of its arc",
              "point": "the point"}[kind[key]]
        sheets_ = sorted({i for i, _ in bs})
        types.append({
            "id": nm, "name": full, "dim": kind[key], "group": kind[key] + "s", "key": key,
            "sig": info["signature"], "vertices": info["vertices"],
            "cells": " + ".join(f"{c}×[{v}v{f}f]" for c, (v, f) in info["cells"]),
            "faces": " + ".join(f"{c}×{s}g" for c, s in info["faces"]),
            "edges": " + ".join(f"{c}×{k}" for c, k in info["edges"]),
            "valence": ", ".join(f"{v}: {c}" for v, c in sorted(val.items())),
            "seed": seed_text(i0, b0), "beta": beta_text(b0), "pieces": len(bs),
            "degrees": {"region": 3, "wall": 2, "line": 1, "point": 0}[kind[key]],
            "locus": f"sheet{'s' if len(sheets_) > 1 else ''} " + ", ".join(str(s) for s in sheets_),
            "symbol": "circle" if kind[key] == "region" else "diamond", "mirrors": [], "bounds": bounds,
            "separates": sep, "example": ex, "where": kind[key] + (f" ({len(bs)} pieces)" if len(bs) > 1 else ""),
            "listed": listed})
        for i, b in bs:
            examples.append({"id": nm, "q": place(i, b), "beta": beta_text(b) + f" · sheet {i}",
                             "seed": seed_text(i, b)})

    # ---------------------------------------------------------------- the domain: ten tetrahedra, its outer faces
    vkey, verts, vlabels = {}, [], []

    def vid(i, k):
        x = np.round(real(i, np.eye(4)[k]), 8)
        t = tuple(x)
        if t not in vkey:
            vkey[t] = len(verts)
            verts.append(place(i, np.eye(4)[k]))
            vlabels.append(f"β{SUB[k]}")                 # (every corner is a copy of the chamber's corner k)
        return vkey[t]
    dfaces, dedges = [], set()
    for i in range(n):
        for k in range(4):
            if (i, k) in tree:
                continue
            loop = [vid(i, m) for m in range(4) if m != k]
            j = sigma[k][i]
            dfaces.append({"loop": loop, "name": f"sheet {i}'s mirror β{SUB[k]} = 0, glued to sheet {j}'s",
                           "kind": "mirror", "ids": []})
            for a in range(3):
                dedges.add(tuple(sorted((loop[a], loop[(a + 1) % 3]))))
    out = {"group": S.name, "order": G.order,
           "domain": {"verts": verts, "labels": vlabels, "edges": [list(e) for e in sorted(dedges)],
                      "faces": dfaces},
           "types": types, "walls": wall_out, "lines": lines_out, "points": points_out, "examples": examples,
           "generator": "ixitic", "edges": edges_out, "shells": {k: dict(v) for k, v in shells.items()},
           "sheets": {"root": root, "tree": sorted([list(t) for t in tree])},
           "unmeshed": [[int(i), int(fi), int(k), rf] for i, fi, k, rf in unmeshed],
           "overlays": _overlays(H, E, h, chart, n, chart.c)}
    path = S.out("map")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"{path}: {len(types)} shapes, {len(wall_out)} walls, {len(lines_out)} line arcs, {len(points_out)} points, "
          f"{len(dfaces)} outer faces; {len(unmeshed)} wall faces not meshed {unmeshed}; "
          f"{os.path.getsize(path) // 1024} KB")
    return out
