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


def _place(tree, sigma, REFL, C, root=0):
    """h_i walking the tree's glued mirrors from the root (h_root = its coset representative)."""
    adj = defaultdict(list)
    for a, b, k in tree:
        adj[a].append((b, k))
        adj[b].append((a, k))
    h, q = {root: C[root]}, [root]
    while q:
        i = q.pop()
        for j, k in adj[i]:
            if j not in h:
                h[j] = h[i] @ REFL[k]
                q.append(j)
    return h


def embed(sigma, REFL, C, E, X):
    """h_i for each sheet, so that the ten chambers h_i C (h_i in ixitic g_i) make one tetrahedron: every spanning tree
    of the glue graph is walked and the union tested (in a gnomonic chart its hull has four corners and the chambers'
    volume). For ixitic one union does (86 of its 8192 trees give it). Without one, the most compact union.
    -> (h, inner: the (sheet, mirror) pairs inside the union, corners: the tetrahedron's corners as (sheet, k))."""
    import itertools
    from scipy.spatial import ConvexHull
    n = len(C)
    edges = sorted({(min(i, sigma[k][i]), max(i, sigma[k][i]), k) for i in range(n) for k in range(4)})

    def is_tree(es):
        par = list(range(n))

        def f(a):
            while par[a] != a:
                a = par[a]
            return a
        for a, b, _ in es:
            ra, rb = f(a), f(b)
            if ra == rb:
                return False
            par[ra] = rb
        return True
    best, tet = None, None
    for es in itertools.combinations(edges, n - 1):
        if not is_tree(es):
            continue
        h = _place(es, sigma, REFL, C)
        P = np.array([h[i] @ X @ e for i in range(n) for e in np.eye(4)])
        P /= np.linalg.norm(P, axis=1)[:, None]
        c = P.mean(0) / np.linalg.norm(P.mean(0))
        if (P @ c).min() <= 0.05:
            continue
        B = np.linalg.svd(np.outer(c, c))[0][:, 1:]
        Q = (P / (P @ c)[:, None]) @ B
        hull = ConvexHull(Q)
        vol = sum(abs(np.linalg.det(Q[4 * i + 1:4 * i + 4] - Q[4 * i])) / 6 for i in range(n))
        if len(hull.vertices) == 4 and abs(vol - hull.volume) < 1e-9 * max(1.0, vol):
            tet = (h, [(int(v) // 4, int(v) % 4) for v in hull.vertices])
            break
        spread = np.arccos(np.clip(P @ c, -1, 1)).max()
        if best is None or spread < best[0]:
            best = (spread, h)
    h, corners = tet if tet else (best[1], None)
    for i in range(n):                                  # (h_i in ixitic g_i: h_i g_i^-1 is an element of ixitic)
        t = h[i] @ C[i].T
        if np.abs(E - t).reshape(len(E), -1).max(1).min() > 1e-9:
            raise ValueError(f"sheet {i} placed outside its coset")
    inner = {(i, k) for i in range(n) for k in range(4)
             if np.abs(h[sigma[k][i]] - h[i] @ REFL[k]).max() < 1e-9}  # (its neighbour across k is in the union)
    return h, inner, corners


class Chart:
    """The gnomonic chart at the centre of the points P (rows): the circumcentre of the domain's four corners when it is
    a tetrahedron (the point at one distance from them), the apex (the corner `up`) pointing up."""

    def __init__(self, P, size=0.47, up=None):
        U = P / np.linalg.norm(P, axis=1)[:, None]
        if len(U) == 4:
            c = np.linalg.solve(U, np.ones(4))
        else:
            c = U.sum(0)
        c /= np.linalg.norm(c)
        if up is not None:
            z = U[up] - (U[up] @ c) * c
            z /= np.linalg.norm(z)
            o = next(k for k in range(len(U)) if k != up)
            x = U[o] - (U[o] @ c) * c - (U[o] @ z) * z
            x /= np.linalg.norm(x)
            y = np.linalg.svd(np.vstack([c, z, x]))[2][-1]
            self.F = np.vstack([x, y, z])
        else:
            self.F = np.linalg.svd(np.outer(c, c))[0][:, 1:].T
        self.c = c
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


def repair_cycle(fns, sheet, fi, ARCi):
    """A face's boundary rebuilt where its traced cycle is wrong: some of its arcs are not on its boundary (their
    middles have other signs than the face's own point on surfaces they do not lie on). This happens where the cycle
    passes a curve lying on many surfaces at once (ixitic sheet 9, face 102: a curve on 13 surfaces; its cycle went off
    along other faces' arcs). The face's arcs are those of its surface whose middles have its signs; dead ends (a spur
    along a special curve) are pruned, and the rest chained at their ends into loops.
    -> the cycle [(arc, forward)] as faces store it, or None when the stored cycle is right (or no loop closes)."""
    F = sheet["faces"][fi]
    k = F["surface"]
    p0 = np.asarray(sheet["pts"][fi], float)
    ref = np.array([np.sign(float(f(p0))) for f in fns])

    def consistent(a_):
        sg = ARCi["segments"][a_]
        y = np.asarray(sg["pts"], float)[len(sg["pts"]) // 2]
        for m_, f in enumerate(fns):
            v = float(f(y))
            if m_ != k and m_ not in sg["on"] and abs(v) > 1e-9 and np.sign(v) != ref[m_]:
                return False
        return True
    if all(consistent(a_) for a_, _ in F["cycle"]):
        return None
    keep = {a_ for a_, sg in enumerate(ARCi["segments"]) if k in sg["on"] and consistent(a_)}
    while True:                                         # (prune dead ends)
        deg = defaultdict(int)
        for a_ in keep:
            e0, e1 = ARCi["segments"][a_]["ends"]
            deg[e0] += 1
            deg[e1] += 1
        spur = {a_ for a_ in keep if min(deg[e] for e in ARCi["segments"][a_]["ends"]) < 2}
        if not spur:
            break
        keep -= spur
    adj = defaultdict(list)
    for a_ in keep:
        for e in ARCi["segments"][a_]["ends"]:
            adj[e].append(a_)
    if any(len(v) != 2 for v in adj.values()):
        return None                                     # (still branching: left as it was)
    cyc, used = [], set()
    for a0 in sorted(keep):
        if a0 in used:
            continue
        e0, e1 = ARCi["segments"][a0]["ends"]
        cyc.append((a0, True))
        used.add(a0)
        cur = e1
        while cur != e0:
            a_ = next(x for x in adj[cur] if x not in used)
            s0, s1 = ARCi["segments"][a_]["ends"]
            cyc.append((a_, s0 == cur))
            used.add(a_)
            cur = s1 if s0 == cur else s0
        break                                           # (one loop: the face's outer boundary)
    return cyc if len(used) == len(keep) else None


def loop_of(cycle, ARCi):
    P = []
    for a_, fw in cycle:
        Q = np.asarray(ARCi["segments"][a_]["pts"], float)
        Q = Q if fw else Q[::-1]
        P += list(Q if not P else Q[1:])
    return np.array(P[:-1])


def mesh_plane(Sf, loop, inside):
    """A face whose surface is singular along part of its edge (its gradient vanishes there, so the normals tri_face
    flattens by are undefined; ixitic sheet 9, face 102): its loop laid flat on its best-fit plane, triangulated, and
    each inner point lifted along the plane's normal to the root of the surface nearest the plane that lies inside the
    face (`inside`: the face's own signs). Every point is then on the surface and in the face; no normal is used."""
    import a4_pieces as P
    import triangle as tr
    L = np.asarray(loop, float)
    m = len(L)
    c = L.mean(0)
    nrm = np.linalg.svd((L - c) @ P.BZ.T, full_matrices=False)[2][-1] @ P.BZ
    nrm = nrm - nrm.mean()
    nrm /= np.linalg.norm(nrm)
    e = np.linalg.svd(np.vstack([np.ones(4) / 2, nrm]))[2][2:]
    Q = np.c_[(L - c) @ e[0], (L - c) @ e[1]]
    if P.crossings(Q):
        return None
    T = tr.triangulate({"vertices": Q, "segments": np.array([[i, (i + 1) % m] for i in range(m)], np.int32)},
                       f"pYq20a{P.MAX_AREA:.3g}")
    V2 = T["vertices"]
    Xv = np.full((len(V2), 4), np.nan)
    Xv[:m] = L
    ts = np.linspace(-0.4, 0.4, 401)
    for i in range(m, len(V2)):
        x = c + V2[i, 0] * e[0] + V2[i, 1] * e[1]
        vals = np.array([Sf.f(x + t * nrm) for t in ts])
        best = None
        for a in np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
            lo, hi = ts[a], ts[a + 1]                   # (bisection: no gradient needed)
            for _ in range(80):
                md = (lo + hi) / 2
                if np.sign(Sf.f(x + md * nrm)) == np.sign(Sf.f(x + lo * nrm)):
                    lo = md
                else:
                    hi = md
            y = x + (lo + hi) / 2 * nrm
            if inside(y) and (best is None or abs((lo + hi) / 2) < best[0]):
                best = (abs((lo + hi) / 2), y)
        if best is not None:
            Xv[i] = best[1]
    good = [i for i in range(m, len(V2)) if not np.isnan(Xv[i, 0])]
    if len(good) < len(V2) - m:                         # (points that lift into the face only: the loop and they,
        Vg = np.vstack([V2[:m], V2[good]])              #  triangulated again with no point added)
        T = tr.triangulate({"vertices": Vg, "segments": np.array([[i, (i + 1) % m] for i in range(m)], np.int32)}, "pY")
        if len(T["vertices"]) != len(Vg):
            return None
        Xv = np.vstack([Xv[:m], Xv[good]])
    return Xv, np.asarray(T["triangles"]).tolist()


def mesh_folded(Sf, loop):
    """A face a4_faces.tri_face cannot mesh because the surface bends away from every flattening direction (sheet 9,
    face 102): the loop laid flat across a normal where it does not cross itself, triangulated, the inner points lifted
    along that normal where they can be, and the rest each put at the mean of its lifted neighbours and moved onto the
    surface along its gradient (repeated until all are on it). Accepted when every triangle faces one way."""
    import a4_pieces as P
    import triangle as tr
    L = np.asarray(loop, float)
    m = len(L)
    tries = [np.mean([P.normal(Sf, x) for x in L[::max(1, m // 40)]], 0)]
    tries += [P.normal(Sf, x) for x in L[::max(1, m // 6)]]
    for nrm in tries:
        nrm = nrm - nrm.mean()
        nrm /= np.linalg.norm(nrm)
        e = np.linalg.svd(np.vstack([np.ones(4) / 2, nrm]))[2][2:]
        c = L.mean(0)
        Q = np.c_[(L - c) @ e[0], (L - c) @ e[1]]
        if P.crossings(Q):
            continue
        T = tr.triangulate({"vertices": Q, "segments": np.array([[i, (i + 1) % m] for i in range(m)], np.int32)},
                           f"pYq20a{P.MAX_AREA:.3g}")
        V2, F = T["vertices"], np.asarray(T["triangles"])
        Xv = np.full((len(V2), 4), np.nan)
        Xv[:m] = L
        for i in range(m, len(V2)):
            y = P.lift(Sf, c + V2[i, 0] * e[0] + V2[i, 1] * e[1], nrm)
            if y is not None:
                Xv[i] = y
        nb = defaultdict(set)
        for a, b, d in F:
            nb[a] |= {b, d}
            nb[b] |= {a, d}
            nb[d] |= {a, b}
        for _ in range(200):
            todo = [i for i in range(m, len(V2)) if np.isnan(Xv[i, 0])]
            if not todo:
                break
            for i in todo:
                known = [Xv[j] for j in nb[i] if not np.isnan(Xv[j, 0])]
                if known:
                    y = P.lift_normal(Sf, np.mean(known, 0))
                    if y is not None:
                        Xv[i] = y
        if np.isnan(Xv).any():
            continue

        def facing():
            cr = np.array([np.cross((Xv[t[1]] - Xv[t[0]]) @ P.BZ.T, (Xv[t[2]] - Xv[t[0]]) @ P.BZ.T) for t in F])
            sn = np.array([P.normal(Sf, Xv[t].mean(0)) @ P.BZ.T for t in F])
            return np.einsum("ij,ij->i", cr, sn)
        for _ in range(60):                             # (inner points smoothed on the surface until none folds over)
            d = facing()
            if (d > 0).all() or (d < 0).all():
                return Xv, F.tolist()
            for i in range(m, len(V2)):
                y = P.lift_normal(Sf, np.mean([Xv[j] for j in nb[i]], 0))
                if y is not None:
                    Xv[i] = y
    return None


def _overlays(H, E, h, chart, n_sheets, centre):
    """Two drawings the page can switch on: the ten H4 chambers (each sheet's edges, labelled), and the cut that
    halves the domain, exactly. Ixoic's extra rotation n carries the domain onto itself: x -> tau x = h_j g^-1 n x,
    where g C is the H4 chamber holding n x and j the ixitic coset of g. Keeping the points nearer the domain's centre
    c than their copy keeps each polychoron once and loses none. On a piece of a sheet where tau is one rotation T
    (the sheet's chamber h_i C met with n^-1 g C, a convex cone) the cut is the plane x . c = (T x) . c, so the cut is
    the union of these planes' convex polygons in the pieces, each found by intersecting half-spaces (flat in the
    gnomonic chart, as every great sphere is)."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, cKDTree
    O = H._cached("ixoic", lambda: H._closure(H._ixitic_generators("ixoic")))
    tE = cKDTree(E.reshape(len(E), -1))
    n = next(o for o in O if tE.query(o.reshape(-1))[0] > 1e-9)
    Hf = H._cached("full", lambda: H._closure(H.REFL))
    C = H.sheet_cosets()
    coset = np.full(len(Hf), -1)
    for j, g in enumerate(C):
        d, _ = tE.query((Hf @ g.T).reshape(len(Hf), -1))
        coset[d < 1e-9] = j
    U = H.UNIT
    c = centre / np.linalg.norm(centre)
    B = np.linalg.svd(np.outer(c, c))[0][:, 1:]        # (x = c + B y: a chart at c, for the half-spaces)
    mid = H.X @ np.ones(4)
    mid /= np.linalg.norm(mid)
    rad = max(np.arccos(np.clip(mid @ (H.X[:, k] / np.linalg.norm(H.X[:, k])), -1, 1)) for k in range(4))
    gmid = Hf @ mid

    def chebyshev(A, b):
        """the centre and radius of the largest ball in {y: A y <= b} (radius <= 0: no interior)."""
        nrm = np.linalg.norm(A, axis=1)
        res = linprog(np.r_[np.zeros(A.shape[1]), -1], A_ub=np.c_[A, nrm], b_ub=b,
                      bounds=[(None, None)] * A.shape[1] + [(0, 1)], method="highs")
        return (res.x[:-1], res.x[-1]) if res.status == 0 else (None, 0.0)
    polys, pieces = [], 0
    for i in range(n_sheets):
        K = U @ h[i].T                                  # (rows a: a . x >= 0 on the sheet's chamber)
        cen = n @ h[i] @ mid
        for gi in np.where(gmid @ cen > np.cos(2 * rad + 1e-6))[0]:
            g = Hf[gi]
            A4_ = np.vstack([K, U @ g.T @ n])           # (the piece: the chamber and n^-1 g C)
            Ay, by = -(A4_ @ B), A4_ @ c                # (a . (c + B y) >= 0  ->  -(a B) y <= a . c)
            y0, rr = chebyshev(Ay, by)
            if rr <= 1e-10:
                continue
            pieces += 1
            T = h[coset[gi]] @ g.T @ n
            w = c - T.T @ c                             # (the cut: w . x = 0)
            if np.linalg.norm(w) < 1e-12:
                continue                                # (tau keeps c: the whole piece is on the cut, none here)
            wy, w0 = w @ B, w @ c                       # (w . c + (w B) y = 0 in the chart)
            p0 = -w0 * wy / (wy @ wy)
            E2 = np.linalg.svd(wy[None])[2][1:].T       # (the plane: y = p0 + E2 s)
            A2, b2 = Ay @ E2, by - Ay @ p0
            s0, r2 = chebyshev(A2, b2)
            if r2 <= 1e-10:
                continue
            from scipy.spatial import HalfspaceIntersection
            V = HalfspaceIntersection(np.c_[A2, -b2], s0).intersections
            V = V[ConvexHull(V).vertices]               # (in order round the polygon)
            polys.append([c + B @ (p0 + E2 @ v) for v in V])
    verts, tris = [], []
    for P in polys:
        o = len(verts)
        verts += [r(chart(x)) for x in P]
        tris += [[o, o + a, o + a + 1] for a in range(1, len(P) - 1)]
    cv, cf, text = [], [], []                           # (the chambers' faces, as swirlprism draws the H4 mirrors)
    for i in range(n_sheets):
        Pc = [r(chart(h[i] @ H.X @ e)) for e in np.eye(4)]
        for k in range(4):
            o = len(cv)
            cv += [Pc[m] for m in range(4) if m != k]
            cf.append([o, o + 1, o + 2])
        text.append({"q": r(chart(h[i] @ H.X @ np.ones(4))), "t": f"sheet {i}"})
    seen = defaultdict(int)                             # (the cut's own edges: those of one polygon only)
    key_ = lambda x: tuple(np.round(x, 7))              # noqa: E731
    for P in polys:
        for a in range(len(P)):
            seen[frozenset((key_(P[a]), key_(P[(a + 1) % len(P)])))] += 1
    outline = [[r(chart(P[a])), r(chart(P[(a + 1) % len(P)]))] for P in polys for a in range(len(P))
               if seen[frozenset((key_(P[a]), key_(P[(a + 1) % len(P)])))] == 1]
    print(f"  the cut: {len(polys)} polygons in {pieces} pieces of the sheets", flush=True)
    return [{"id": "cells", "label": "the ten H4 chambers (sheets)", "checked": False, "text": text,
             "surface": {"verts": cv, "faces": cf}, "style": "mirror"},
            {"id": "bisector", "label": "the cut halving the domain (Ixoic's extra rotation)", "checked": False,
             "surface": {"verts": verts, "faces": tris}, "lines": outline}]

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
    h, inside, big = embed(sigma, H.REFL, C, E, H.X)
    n = len(S.sheets)

    def real(i, b):
        return h[i] @ H.X @ np.asarray(b, float)

    if big:                                             # (one tetrahedron: its corners, the beta_1 corner up)
        BIG = np.array([real(i, np.eye(4)[k]) for i, k in big])
        chart = Chart(BIG, up=next((m for m, (_i, k) in enumerate(big) if k == 0), 0))
    else:
        chart = Chart(np.array([real(i, e) for i in range(n) for e in np.eye(4)]))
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

    from make_hyic_page import ixitic_name          # (one naming for the viewer and the Hyic Isogonals page)

    def names_of(k):
        label, full, listed, _page = ixitic_name(ident[k])
        short = label.split(" (")[0]
        nm_ = short.lower().replace(" ", "_")
        full_ = (full or label) + (f" (suggested rename; listed as {listed[0]}, {listed[1]})" if listed else "")
        return nm_, full_, bool(full) and not listed and ident[k] in LIST
    disp = {k: names_of(k) for k in kind}
    ident = {k: d[0] for k, d in disp.items()}

    # ---------------------------------------------------------------- walls
    def inner_dup(i, fi):
        """a wall face on a mirror inside the domain is drawn from the lower sheet only (the other holds the same face)."""
        k = SH[i]["faces"][fi]["surface"]
        return k < 4 and (i, k) in inside and sigma[k][i] < i

    walls, unmeshed, repaired = defaultdict(list), [], []
    all_fns = {i: [sp.lambdify([exactspec.B], e, "numpy") for e in specs[i].exprs] for i in range(n)}
    for (i, fi, rf, ra, rb) in X["walls"]:
        if inner_dup(i, fi):
            continue
        F = SH[i]["faces"][fi]
        k = F["surface"]
        planar = sp.Poly(specs[i].exprs[k], *exactspec.B).total_degree() == 1
        loops = [np.asarray(F["loop"], float)] + [np.asarray(q, float) for q in F.get("holes", [])]
        cyc = repair_cycle(all_fns[i], SH[i], fi, ARC[i])  # (a traced cycle that strays off the face: rebuilt)
        if cyc is not None:
            SH[i]["faces"][fi] = F = dict(F, cycle=cyc, loop=loop_of(cyc, ARC[i]), holes=[])
            loops = [F["loop"]]
            repaired.append((i, fi))
        res = AF.tri_face(surfs[i][k], loops, planar)
        if res is None:                                 # (cusp overlaps cut out of the loop, then again)
            res = AF.tri_face(surfs[i][k], [untangle(q) for q in loops], planar)
        if res is None and len(loops) == 1:             # (a surface singular along the face's edge: flat, lifted in it)
            p0_ = np.asarray(SH[i]["pts"][fi], float)
            ref_ = [np.sign(float(f(p0_))) for f in all_fns[i]]

            def inside_(y, i=i, k=k, ref_=ref_):
                return (y >= -1e-12).all() and all(m_ == k or abs(v) < 1e-9 or np.sign(v) == ref_[m_]
                                                   for m_, v in enumerate(float(f(y)) for f in all_fns[i]))
            res = mesh_plane(surfs[i][k], untangle(loops[0]), inside_)
        if res is None and len(loops) == 1:             # (a surface bending away from every flattening)
            res = mesh_folded(surfs[i][k], untangle(loops[0]))
        if res is None:                                 # (counted and named in the output; not drawn)
            unmeshed.append((i, fi, k, rf))
            continue
        V, T = res
        # (the sides drawn beside it: on an outer face of the domain only its own sheet's side lies next to it in the
        #  drawing; the glued sheet's region there is drawn at the partner face, elsewhere)
        near = (ra,) if k < 4 and (i, k) not in inside else (ra, rb)
        walls[rf].append((i, fi, np.asarray(V, float), np.asarray(T, int), near))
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
        if kind.get(key) != "region":                   # (a face reading a region's own shape between two regions
            wall_out.append({"id": ident[key], "verts": verts, "faces": tris})   # is their boundary, no wall)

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
        elif kind[key] == "line":                       # (one seed per connected stretch of the line, its arcs
            arcs = line_arcs[key]                       #  joined where they share an end on the sphere)
            ends = [[tuple(np.round(real(i, np.asarray(sg["pts"], float)[e]), 7)) for e in (0, -1)] for i, sg in arcs]
            par = list(range(len(arcs)))

            def fnd(a_):
                while par[a_] != a_:
                    a_ = par[a_]
                return a_
            at = defaultdict(list)
            for a_, (p0, p1) in enumerate(ends):
                at[p0].append(a_)
                at[p1].append(a_)
            for ids in at.values():
                for a_ in ids[1:]:
                    par[fnd(a_)] = fnd(ids[0])
            comp = defaultdict(list)
            for a_ in range(len(arcs)):
                comp[fnd(a_)].append(a_)
            for ids in comp.values():
                i, sg = arcs[max(ids, key=lambda a_: len(arcs[a_][1]["pts"]))]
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

    # ---------------------------------------------------------------- outlines, from the exact arcs
    # (two faces share an edge where an arc of one runs along an arc of the other: the arc's middle within 1e-4 of the
    #  other's traced curve; the two sheets of a mirror split the same curve at different points, so arcs are matched
    #  by where they lie, not by their ends. A wall's outline: its arcs met by no other face of it (its edge), and
    #  every arc of it reading a line shape (a named line lying on it, at its edge or across it). A region's: the
    #  arcs where two different walls of its shell meet (dashed), and the line arcs on its shell (solid). Arcs on the
    #  domain's outer faces are not edges: the shape goes on across the glue)
    from scipy.spatial import cKDTree as _KD
    drawn = [(i, fi, rf, near) for rf, parts in walls.items() for (i, fi, _V, _T, near) in parts]
    fid = {(i, fi): n_ for n_, (i, fi, _rf, _nr) in enumerate(drawn)}
    arcs_of, VP, VO = {}, [], []
    for (i, fi, _rf, _nr) in drawn:
        L_ = []
        for a_, _fw in SH[i]["faces"][fi]["cycle"]:
            P = np.array([real(i, q) for q in np.asarray(ARC[i]["segments"][a_]["pts"], float)])
            P /= np.linalg.norm(P, axis=1)[:, None]
            L_.append((a_, P))
            for m_ in range(len(P) - 1):
                VP.append((P[m_] + P[m_ + 1]) / 2)
                VO.append((fid[(i, fi)], len(L_) - 1, m_))
        arcs_of[(i, fi)] = L_
    tree_ = _KD(np.array(VP))
    if big:
        BIGu = BIG / np.linalg.norm(BIG, axis=1)[:, None]
        oplanes = [np.linalg.svd(np.delete(BIGu, f, 0))[2][-1] for f in range(4)]
    else:
        oplanes = []

    def on_outer(x):
        return any(abs(p_ @ x) < 1e-7 for p_ in oplanes)

    def met_by(i, fi, P):
        """the drawn faces (other than this one) one of whose arcs runs through this arc's middle."""
        x = P[len(P) // 2]
        out_ = set()
        for j in tree_.query_ball_point(x, 0.05):
            f2, l2, m_ = VO[j]
            if f2 == fid[(i, fi)]:
                continue
            Q = arcs_of[drawn[f2][:2]][l2][1]
            A_, B_ = Q[m_], Q[m_ + 1]
            t = np.clip((x - A_) @ (B_ - A_) / max((B_ - A_) @ (B_ - A_), 1e-30), 0, 1)
            if np.linalg.norm(A_ + t * (B_ - A_) - x) < 1e-4:
                out_.add(f2)
        return out_

    def line_of(i, a_):
        lk = areads[str(i)].get(str(a_))
        return ident[lk] if kind.get(lk) == "line" else ""
    outlines_out, open_edges = {}, {}
    seen_line = defaultdict(set)
    for key in walls:
        if key not in ident or kind.get(key) == "region":
            continue
        mine = {fid[(i, fi)] for (i, fi, _V, _T, _n) in walls[key]}
        ol = []
        for (i, fi, _V, _T, _n) in walls[key]:
            for a_, P in arcs_of[(i, fi)]:
                ln = line_of(i, a_)
                mk = tuple(np.round(P[len(P) // 2], 6))
                if ln:
                    if mk not in seen_line[key]:
                        seen_line[key].add(mk)
                        ol.append({"line": ln, "pts": [r(chart(q)) for q in P]})
                    continue
                if on_outer(P[len(P) // 2]) or (met_by(i, fi, P) & mine):
                    continue
                ol.append({"line": "", "pts": [r(chart(q)) for q in P]})
        outlines_out[ident[key]] = ol
    shell_faces = defaultdict(set)
    for n_, (i, fi, rf, near) in enumerate(drawn):
        for g in near:
            if g in ident and kind.get(g) == "region":
                shell_faces[g].add(n_)
    for g, fs in shell_faces.items():
        ol, seen_, opened = [], set(), 0
        for n_ in fs:
            i, fi, rf, _nr = drawn[n_]
            for a_, P in arcs_of[(i, fi)]:
                x = P[len(P) // 2]
                mk = tuple(np.round(x, 6))
                if mk in seen_:
                    continue
                ln = line_of(i, a_)
                if on_outer(x) and not ln:
                    continue
                others = met_by(i, fi, P) & fs
                if ln:
                    seen_.add(mk)
                    ol.append({"line": ln, "pts": [r(chart(q)) for q in P]})
                elif not others:
                    opened += 1                         # (an edge of the shell inside the domain: not closed there)
                elif any(drawn[o][2] != rf for o in others):
                    seen_.add(mk)
                    ol.append({"line": "", "pts": [r(chart(q)) for q in P]})
        outlines_out[ident[g]] = ol
        open_edges[ident[g]] = opened
    print("  regions' shells, edges left open inside the domain:",
          {k: v for k, v in open_edges.items() if v} or "none", flush=True)

    # ---------------------------------------------------------------- the domain
    # (one tetrahedron of ten chambers: its four corners, six edges and four faces; each face is made of chamber faces
    #  glued to chamber faces on other faces, named. Without one, every outer chamber face)
    outer = [(i, k) for i in range(n) for k in range(4) if (i, k) not in inside]
    if big:
        verts = [place(i, np.eye(4)[k]) for i, k in big]
        vlabels = [f"β{SUB[k]}" for _i, k in big]
        BIGn = BIG / np.linalg.norm(BIG, axis=1)[:, None]

        def face_of(i, k):                              # (the big face holding this chamber face: the corner it misses)
            pts = [real(i, np.eye(4)[m]) for m in range(4) if m != k]
            for f in range(4):
                nf = np.linalg.svd(np.delete(BIGn, f, 0))[2][-1]
                if all(abs(nf @ q) < 1e-9 for q in pts):
                    return f
            raise ValueError(f"sheet {i}'s mirror {k} lies on no face of the domain")
        glued = defaultdict(set)
        for i, k in outer:
            glued[face_of(i, k)].add(face_of(sigma[k][i], k))
        dfaces = []
        for f in range(4):
            loop = [m for m in range(4) if m != f]
            to = sorted(glued[f])
            dfaces.append({"loop": loop, "name": f"the face opposite corner {f + 1} ({vlabels[f]}): glued to "
                           + (" and ".join(("itself" if t == f else f"the face opposite corner {t + 1}") for t in to)),
                           "kind": "mirror", "ids": []})
        dedges = {(a, b) for a in range(4) for b in range(a + 1, 4)}
    else:
        vkey, verts, vlabels = {}, [], []

        def vid(i, k):
            t = tuple(np.round(real(i, np.eye(4)[k]), 8))
            if t not in vkey:
                vkey[t] = len(verts)
                verts.append(place(i, np.eye(4)[k]))
                vlabels.append(f"β{SUB[k]}")
            return vkey[t]
        dfaces, dedges = [], set()
        for i, k in outer:
            loop = [vid(i, m) for m in range(4) if m != k]
            dfaces.append({"loop": loop, "name": f"sheet {i}'s mirror β{SUB[k]} = 0, glued to sheet {sigma[k][i]}'s",
                           "kind": "mirror", "ids": []})
            for a in range(3):
                dedges.add(tuple(sorted((loop[a], loop[(a + 1) % 3]))))
    out = {"group": S.name, "order": G.order,
           "domain": {"verts": verts, "labels": vlabels, "edges": [list(e) for e in sorted(dedges)],
                      "faces": dfaces},
           "types": types, "walls": wall_out, "outlines": outlines_out, "open_edges": open_edges, "lines": lines_out, "points": points_out, "examples": examples,
           "generator": "ixitic", "edges": edges_out, "shells": {k: dict(v) for k, v in shells.items()},
           "sheets": {"inner": sorted([list(t) for t in inside]), "corners": [list(t) for t in big] if big else None},
           "unmeshed": [[int(i), int(fi), int(k), rf] for i, fi, k, rf in unmeshed],
           "repaired": [[int(i), int(fi)] for i, fi in repaired],
           "overlays": _overlays(H, E, h, chart, n, chart.c)}
    path = S.out("map")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"{path}: {len(types)} shapes, {len(wall_out)} walls, {len(lines_out)} line arcs, {len(points_out)} points, "
          f"{len(dfaces)} faces of the domain{' (one tetrahedron)' if big else ''}; face cycles rebuilt {repaired}; {len(unmeshed)} wall faces not meshed {unmeshed}; "
          f"{os.path.getsize(path) // 1024} KB")
    return out
