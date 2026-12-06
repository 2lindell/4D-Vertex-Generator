"""The viewer map of a symmetry drawn on one tetrahedron (viewer = "single"), from the package's own exact map
(GUIDE 2-3), in the layout ../a4_atlas/build_page.py reads (<out_dir>/<name>_map.json).

  * the chart: the gnomonic chart at the domain's circumcentre (Chart: true proportions, mirrors flat), the face
    opposite the last corner level and that corner up;
  * walls: every face symmap.sphere found to be a wall, meshed inside its exact loop (a4_faces.tri_face: no point added
    on the rim, inner points put on the surface); a wall's pieces are its faces' meshes joined where they share rim
    points; its sides are the regions sphere read beside it;
  * shells: a region's shell is the wall faces with the region on one side (never a face of the domain as such);
  * lines: the arcs reading a line shape, each stored once; points: the map points reading a point shape;
  * edges: the arcs where two walls meet with no named line there (drawn dashed);
  * degenerate (flat) shapes: the faces, arcs and points reading no polychoron, read as the polyhedron or dyad their
    orbit spans (polytope.flat_describe), shown apart (dim "flat") and never counted among the polychora;
  * types: each shape's name from the definition's atlas (shapes()) and the community list, its hull read at its seed;
    bounds and separates from the map's geometry (GUIDE 3.6);
  * seeds: a region's at the domain's centre point of equal betas (the deepest point when the region fills the
    domain; else its pieces' deepest face side point), a wall's at its largest face's deepest point, a line's at its
    arc's middle, a point at itself. Every one is read again and must read its shape.

    python -m symmap <name> view
"""
from __future__ import annotations

import itertools
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import sympy as sp

from .definition import RESEARCH

A4 = os.path.join(RESEARCH, "a4_atlas")
if A4 not in sys.path:
    sys.path.insert(0, A4)
sys.path.insert(0, os.path.join(RESEARCH, "pages"))

DIGITS = 6
SUB = "₁₂₃₄"


def r(v):
    return [round(float(t), DIGITS) for t in v]


class Chart:
    """The domain as it is on the 3-sphere: the gnomonic chart at its circumcentre (the point at one distance from
    its four corners), so mirrors and every great sphere are flat planes and the tetrahedron keeps its true proportions
    as nearly as a flat chart can. Turned so that the face opposite corner `apex` (for the prism groups, the prism
    mirror h = 0, its corners the base polyhedron's axes) lies level and the apex points up: a [p,3,2] chamber is a tall
    tetrahedron over the [p,3] triangle, narrower the larger p is."""

    def __init__(self, Wf, size=0.47, apex=3):
        U = Wf / np.linalg.norm(Wf, axis=0)
        c = np.linalg.solve(U.T, np.ones(4))
        c /= np.linalg.norm(c)
        z = U[:, apex] - (U[:, apex] @ c) * c
        z /= np.linalg.norm(z)
        o = next(k for k in range(4) if k != apex)
        x = U[:, o] - (U[:, o] @ c) * c - (U[:, o] @ z) * z
        x /= np.linalg.norm(x)
        y = np.linalg.svd(np.vstack([c, z, x]))[2][-1]
        if np.linalg.det(np.vstack([x, y, z, c])) < 0:
            y = -y
        self.W, self.c, self.F = Wf, c, np.vstack([x, y, z])
        P = np.array([self.F @ (U[:, k] / (U[:, k] @ c)) for k in range(4)])
        self.mid = (P.max(0) + P.min(0)) / 2
        self.s = size / np.abs(P - self.mid).max()

    def __call__(self, b):
        X = self.W @ np.asarray(b, float)
        return self.s * (self.F @ (X / (X @ self.c)) - self.mid)


def build(S):
    import a4_exact as E
    import a4_faces as AF
    import exactspec
    from datapath import DP
    from symmetry_list import entries
    LIST = entries()
    SP = exactspec.get(S.sheets[0])
    G = S.group()
    M = np.asarray(S.M, float)
    X = pickle.load(open(S.out("exact", "pkl"), "rb"))
    sh = X["sheets"][0]
    faces = sh["faces"]
    ARC = pickle.load(open(DP(f"a4_arcs_{S.sheets[0]}.pkl"), "rb"))
    areads = json.load(open(S.out("arcs")))["0"]
    preads = json.load(open(S.out("points")))["0"]
    chart = Chart(G.Wf)
    atlas = {a["key"]: a for a in S.shapes()}
    reg_keys = {v["key"] for v in X["volumes"]}
    wall_keys = {w[2] for w in X["walls"]}
    line_keys = {k for k in areads.values() if k and k not in reg_keys | wall_keys}
    point_keys = {k for k in preads.values() if k and k not in reg_keys | wall_keys | line_keys}
    kind = {**{k: "point" for k in point_keys}, **{k: "line" for k in line_keys}, **{k: "wall" for k in wall_keys},
            **{k: "region" for k in reg_keys}}
    missing = [k for k in kind if k not in atlas]
    if missing:
        raise ValueError(f"shapes on the map with no name in the definition's atlas: {missing}")
    ident = {k: atlas[k]["name"].lower() for k in kind}

    def beta_of(b):
        v = M @ np.asarray(b, float)
        return v / v.sum()

    def beta_text(b):
        return "(" + ", ".join(f"{t:.4f}" for t in beta_of(b)) + ")"

    Qs = np.asarray(S.seed_basis, float) if S.seed_basis is not None else np.eye(4)

    def seed_text(b):
        x = Qs @ G.x(b)
        return ", ".join(f"{t:.12f}" for t in x / np.linalg.norm(x))

    # ---------------------------------------------------------------- walls, meshed inside their exact loops
    surfs = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    walls = defaultdict(list)                           # key -> [(face, V (b), T, sides)]
    for (_i, fi, rf, ra, rb) in X["walls"]:
        F = faces[fi]
        k = F["surface"]
        planar = sp.Poly(SP.exprs[k], *exactspec.B).total_degree() == 1
        loops = [np.asarray(F["loop"], float)] + [np.asarray(h, float) for h in F.get("holes", [])]
        res = AF.tri_face(surfs[k], loops, planar)
        if res is None:
            raise ValueError(f"face {fi} (surface {k}) of wall {rf} did not mesh")
        V, T = res
        walls[rf].append((fi, np.asarray(V, float), np.asarray(T, int), (ra, rb)))
    wall_out, shells = [], defaultdict(lambda: {"verts": [], "faces": [], "edges": []})
    pieces, wall_pieces = {}, {}
    for key, parts in walls.items():
        verts, tris, off = [], [], 0
        par = list(range(len(parts)))                  # (pieces: faces joined where they share an arc,

        def find(a):                                    #  two or more rim points)
            while par[a] != a:
                a = par[a]
            return a
        rims = [{tuple(np.round(v, 9)) for v in np.asarray(faces[p[0]]["loop"], float)} for p in parts]
        for a in range(len(parts)):
            for b_ in range(a):
                if len(rims[a] & rims[b_]) >= 2:
                    par[find(a)] = find(b_)
        pieces[key] = len({find(a) for a in range(len(parts))})
        comps = defaultdict(list)
        for a in range(len(parts)):
            comps[find(a)].append(parts[a][0])
        wall_pieces[key] = list(comps.values())
        for fi, V, T, sides in parts:
            verts += [r(chart(v)) for v in V]
            tris += (T + off).tolist()
            for reg in sides:
                if reg is None:
                    continue
                S_ = shells[ident[reg]]
                o = len(S_["verts"])
                S_["verts"] += [r(chart(v)) for v in V]
                S_["faces"] += (T + o).tolist()
            off += len(V)
        wall_out.append({"id": ident[key], "verts": verts, "faces": tris})

    # ---------------------------------------------------------------- lines, points, edges
    segs = ARC["segments"]
    on_wall_surf = defaultdict(set)                     # surface -> wall keys lying on it
    for (_i, fi, rf, _a, _b) in X["walls"]:
        on_wall_surf[faces[fi]["surface"]].add(rf)
    lines_out, edges_out, line_arcs = [], [], defaultdict(list)
    for ai, k in areads.items():
        sg = segs[int(ai)]
        pts = [r(chart(p)) for p in np.asarray(sg["pts"], float)]
        if k in line_keys:
            lines_out.append({"id": ident[k], "pts": pts})
            line_arcs[k].append(sg)
        elif sum(1 for s in sg["on"] if on_wall_surf.get(s)) >= 2:
            edges_out.append({"pts": pts})
    points_out = []
    for pi, k in preads.items():
        if k in point_keys:
            b = np.asarray(ARC["points"][int(pi)], float)
            points_out.append({"id": ident[k], "q": r(chart(b)), "beta": beta_text(b), "seed": seed_text(b)})

    # ---------------------------------------------------------------- types
    def mirrors_of(key):
        if kind[key] == "wall":
            return sorted({faces[fi]["surface"] for (_i, fi, rf, _a, _b) in X["walls"] if rf == key and
                           faces[fi]["surface"] < 4})
        if kind[key] == "line":
            return sorted({s for sg in line_arcs[key] for s in sg["on"] if s < 4})
        return []

    def wall_lines(key):
        surf = {faces[fi]["surface"] for (_i, fi, rf, _a, _b) in X["walls"] if rf == key}
        return sorted({ident[k] for k, sgs in line_arcs.items() if any(set(sg["on"]) & surf for sg in sgs)})

    # (one seed in every piece, GUIDE 3.5: a region's in each of its volumes, at the sample farthest from the
    #  domain's faces and the walls' surfaces that still reads it; a wall's at the deepest point of each piece's
    #  largest face; a line's at the middle of each arc; a point at itself)
    from .polytope import domain_samples
    inner = list(range(4, len(SP.exprs)))
    fns = [sp.lambdify([exactspec.B], SP.exprs[k], "numpy") for k in inner]
    gfs = [[sp.lambdify([exactspec.B], sp.diff(SP.exprs[k], v), "numpy") for v in exactspec.B] for k in inner]
    samples = domain_samples(4000, 7)
    piece_vol = {p: n for n, v in enumerate(X["volumes"]) for _i, p in v["pieces"]}

    def depth(b):
        d = (M @ b) / np.abs(M @ b).sum()
        out = d.min()
        for f, g in zip(fns, gfs):
            gv = np.array([float(t(b)) for t in g])
            out = min(out, abs(float(f(b))) / max(np.linalg.norm(gv), 1e-12))
        return out

    def deep_seeds(key):
        """[(piece, b)]: the deepest point of every piece."""
        if kind[key] == "region":
            best = {}
            for b in samples:
                sig = tuple(int(np.sign(float(f(b)))) for f in fns)
                v = piece_vol.get(sh["pid"].get(sig))
                if v is None or X["volumes"][v]["key"] != key:
                    continue
                best.setdefault(v, []).append((depth(b), tuple(b)))
            out = []
            for v in sorted({piece_vol[p] for p in piece_vol if X["volumes"][piece_vol[p]]["key"] == key}):
                for _d, b in sorted(best.get(v, []), reverse=True)[:20]:
                    if G.describe(np.array(b), 1e-7) and G.describe(np.array(b), 1e-7)["key"] == key:
                        out.append((v, np.array(b)))
                        break
                else:
                    out.append((v, None))
            return out
        if kind[key] == "wall":
            return [(n, np.asarray(sh["pts"][max(comp, key=lambda fi: len(faces[fi]["loop"]))], float))
                    for n, comp in enumerate(wall_pieces[key])]
        if kind[key] == "line":
            return [(n, np.asarray(sg["pts"], float)[len(sg["pts"]) // 2]) for n, sg in enumerate(line_arcs[key])]
        return [(n, np.asarray(ARC["points"][int(pi)], float))
                for n, pi in enumerate(pi for pi, k in preads.items() if k == key)]

    # (GUIDE 3.5: every marker at a uniform point of the main symmetry where one lies in the piece: the definition's
    #  seed_points, the same chamber points for every symmetry drawn on that chamber; else the piece's deepest point)
    uniform = [np.asarray(b, float) / np.sum(b) for b, _lab in (S.seed_points() if S.seed_points else [])]
    ureads = {i: G.describe(b, 1e-7) for i, b in enumerate(uniform)}
    all_fns = [sp.lambdify([exactspec.B], e, "numpy") for e in SP.exprs]

    def piece_of(key, b):
        if kind[key] == "region":
            sig = [int(np.sign(float(f(b)))) if abs(float(f(b))) > 1e-12 else 0 for f in fns]
            vols = set()                                # (on a surface that is no wall there: the pieces either side)
            for fill in itertools.product((1, -1), repeat=sig.count(0)):
                it = iter(fill)
                v = piece_vol.get(sh["pid"].get(tuple(t if t else next(it) for t in sig)))
                if v is not None:
                    vols.add(v)
            return vols.pop() if len(vols) == 1 else None
        if kind[key] == "wall":
            on = [n for n, comp in enumerate(wall_pieces[key])
                  if any(abs(float(all_fns[faces[fi]["surface"]](b))) < 1e-10 for fi in comp)]
            return min(on, key=lambda n: min(np.linalg.norm(np.asarray(faces[fi]["loop"], float) - b, axis=1).min()
                                            for fi in wall_pieces[key][n])) if on else None
        if kind[key] == "line":
            def to_arc(P):
                A, Bq = P[:-1], P[1:]
                t = np.clip(np.einsum("ij,ij->i", b - A, Bq - A) / np.maximum(np.einsum("ij,ij->i", Bq - A, Bq - A),
                                                                               1e-30), 0, 1)
                return np.linalg.norm(A + t[:, None] * (Bq - A) - b, axis=1).min()
            d = [to_arc(np.asarray(sg["pts"], float)) for sg in line_arcs[key]]
            return int(np.argmin(d)) if min(d) < 1e-6 else None
        return None

    seed_how = {}

    def seeds_of(key):
        got = {}
        for i, b in enumerate(uniform):
            if ureads[i] is not None and ureads[i]["key"] == key:
                pc = piece_of(key, b)
                if pc is not None and pc not in got:
                    got[pc] = b
        out, n_uni = [], 0
        for pc, b in deep_seeds(key):
            if pc in got:
                out.append(got[pc])
                n_uni += 1
            elif b is not None:
                out.append(b)
        seed_how[key] = (n_uni, len(out))
        return out

    types, examples = [], []
    order = {"region": 0, "wall": 1, "line": 2, "point": 3}
    for key in sorted(kind, key=lambda k: (order[kind[k]], ident[k])):
        bs = seeds_of(key)
        if not bs:
            raise ValueError(f"no seed of {ident[key]} found in the domain")
        b = bs[0]
        info = G.describe(b, 1e-7)
        if info is None or info["key"] != key:
            raise ValueError(f"the seed of {ident[key]} does not read its shape")
        nm = atlas[key]["name"]
        e = LIST.get(nm.lower(), {})
        sides = sorted({ident[s] for (_i, _f, rf, ra, rb) in X["walls"] if rf == key for s in (ra, rb) if s})
        if kind[key] == "region":
            bounds = sorted({ident[w[2]] for w in X["walls"] if key in (w[3], w[4])} |
                            {ln for w in X["walls"] if key in (w[3], w[4]) for ln in wall_lines(w[2])})
            sep = []
        elif kind[key] == "wall":
            bounds, sep = wall_lines(key), sides
        elif kind[key] == "line":
            bounds = []
            sep = sorted({ident[w] for sg in line_arcs[key] for s in sg["on"] for w in on_wall_surf.get(s, ())})
        else:
            bounds, sep = [], []
        mir = mirrors_of(key)
        npieces = len(bs)
        dims = {"region": 3, "wall": 2, "line": 1, "point": 0}[kind[key]]
        deep_txt = {"region": "the seed deepest in its piece (farthest from the mirrors and walls)",
                    "wall": "the deepest point of its face", "line": "the middle of its arc",
                    "point": "the point"}[kind[key]]
        nu, nall = seed_how[key]
        main = S.seed_points_name or "the main symmetry"
        example = (f"{main}'s uniform point (equal β on its ringed mirrors)" if nu == nall else
                   deep_txt if nu == 0 else
                   f"{main}'s uniform point; in {nall - nu} of its {nall} pieces, where none lies, {deep_txt}")
        val = defaultdict(int)
        for n_, v_ in info["edges"]:
            val[v_] += n_
        types.append({
            "id": ident[key], "name": e.get("full", nm), "dim": kind[key], "group": kind[key] + "s", "key": key,
            "sig": info["signature"], "vertices": info["vertices"],
            "cells": " + ".join(f"{n}×[{v}v{f}f]" for n, (v, f) in info["cells"]),
            "faces": " + ".join(f"{n}×{s}g" for n, s in info["faces"]),
            "edges": " + ".join(f"{n}×{k}" for n, k in info["edges"]),
            "valence": ", ".join(f"{v}: {n}" for v, n in sorted(val.items())),
            "seed": seed_text(b), "beta": beta_text(b), "pieces": npieces, "degrees": dims,
            "locus": (" and ".join(f"β{SUB[m]} = 0" for m in mir) and "on " + " and ".join(f"β{SUB[m]} = 0"
                                                                                       for m in mir)),
            "symbol": "circle" if kind[key] == "region" else "diamond", "mirrors": mir, "bounds": bounds,
            "separates": sep, "example": example,
            "where": kind[key] + (f" ({npieces} pieces)" if npieces > 1 else ""),
            "listed": atlas[key].get("listed", True)})
        for b_ in bs:
            if G.describe(b_, 1e-7)["key"] != key:
                raise ValueError(f"a seed of {ident[key]} does not read its shape")
            examples.append({"id": ident[key], "q": r(chart(b_)), "beta": beta_text(b_), "seed": seed_text(b_)})

    # ---------------------------------------------------------------- degenerate (flat) shapes
    # (seeds making no polychoron: faces, arcs and points of the map reading nothing, read again as the polyhedron or
    #  dyad their orbit spans (polytope.flat_describe). Kinds as for the polychora: a flat shape of the faces; one
    #  of the arcs that no face has; one of the points that no face or arc has)
    flat_faces = defaultdict(list)
    for fi in sorted(sh["pts"]):
        if sh["freads"].get(fi) is None:
            d = G.flat_describe(np.asarray(sh["pts"][fi], float))
            if d:
                flat_faces[d["key"]].append((fi, d))
    flat_arcs = defaultdict(list)
    for ai, k in areads.items():
        if k is None:
            sg = segs[int(ai)]
            d = G.flat_describe(np.asarray(sg["pts"], float)[len(sg["pts"]) // 2])
            if d and d["key"] not in flat_faces:
                flat_arcs[d["key"]].append((sg, d))
    flat_pts = defaultdict(list)
    for pi, k in preads.items():
        if k is None:
            b = np.asarray(ARC["points"][int(pi)], float)
            d = G.flat_describe(b)
            if d and d["key"] not in flat_faces and d["key"] not in flat_arcs:
                flat_pts[d["key"]].append((b, d))
    flat_ids = {}
    for group, fdim in ((flat_faces, 2), (flat_arcs, 1), (flat_pts, 0)):
        for key, items in group.items():
            d = items[0][1]
            fid = d["id"] if d["id"] not in ident.values() and d["id"] not in flat_ids.values() else d["id"] + "-" + \
                {2: "f", 1: "e", 0: "p"}[fdim]
            flat_ids[key] = fid
            if fdim == 2:
                verts, tris, off, seeds = [], [], 0, []
                for fi, _d in items:
                    F = faces[fi]
                    res = AF.tri_face(surfs[F["surface"]], [np.asarray(F["loop"], float)], True)
                    if res is None:
                        raise ValueError(f"the flat face {fi} did not mesh")
                    V, T = res
                    verts += [r(chart(v)) for v in V]
                    tris += (np.asarray(T, int) + off).tolist()
                    off += len(V)
                    seeds.append(np.asarray(sh["pts"][fi], float))
                wall_out.append({"id": fid, "verts": verts, "faces": tris})
                where = "the prism mirror's face" if len(items) == 1 else f"{len(items)} faces of the map"
            elif fdim == 1:
                for sg, _d in items:
                    lines_out.append({"id": fid, "pts": [r(chart(p)) for p in np.asarray(sg["pts"], float)]})
                seeds = [np.asarray(sg["pts"], float)[len(sg["pts"]) // 2] for sg, _d in items]
                where = "an edge of the map" if len(items) == 1 else f"{len(items)} edges of the map"
            else:
                seeds = [b for b, _d in items]
                where = "a point of the map" if len(items) == 1 else f"{len(items)} points of the map"
            for b_ in seeds:
                examples.append({"id": fid, "q": r(chart(b_)), "beta": beta_text(b_), "seed": seed_text(b_)})
            what = {3: "a polyhedron", 1: "a dyad (two points)"}.get(d["dim"], "flat")
            types.append({
                "id": fid, "name": d["name"], "dim": "flat", "flatDim": fdim, "group": "flat", "key": key,
                "sig": d["signature"], "vertices": d["vertices"], "cells": None, "flatFaces": d["faces"],
                "flatSymmetry": d["symmetry"], "flatSame": d.get("same"),
                "seed": seed_text(seeds[0]), "beta": beta_text(seeds[0]), "pieces": len(seeds), "degrees": fdim,
                "locus": "", "symbol": "diamond", "mirrors": [], "bounds": [], "separates": [],
                "example": {2: "the deepest point of its face", 1: "the middle of its arc", 0: "the point"}[fdim],
                "where": f"flat: {what} ({d['symmetry']} symmetry), on {where}", "listed": True})

    # ---------------------------------------------------------------- the domain
    corners = np.eye(4)
    flat = {fi for fi in sh["pts"] if faces[fi]["surface"] < 4 and sh["freads"].get(fi) is None}
    flat_k = {faces[fi]["surface"] for fi in flat}
    dfaces = []
    for k in range(4):
        loop = [j for j in range(4) if j != k]
        name = f"the mirror β{SUB[k]} = 0" + (": the polytope is flat here (no polychoron)" if k in flat_k else "")
        dfaces.append({"loop": loop, "name": name, "kind": "mirror", "ids": []})
    out = {"group": S.name, "order": G.order,
           "domain": {"verts": [r(chart(c)) for c in corners],
                      "edges": [[a, b] for a in range(4) for b in range(a + 1, 4)], "faces": dfaces},
           "types": types, "walls": wall_out, "lines": lines_out, "points": points_out, "examples": examples,
           "generator": S.generator, "edges": edges_out, "shells": {k: dict(v) for k, v in shells.items()}}
    path = S.out("map")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"{path}: {len(types)} shapes ({', '.join(t['id'] for t in types)}), {len(wall_out)} walls, "
          f"{len(lines_out)} line arcs, {len(points_out)} points; {os.path.getsize(path) // 1024} KB")
    return out
