"""The viewer map of a symmetry drawn on one tetrahedron (viewer = "single"), from the package's own exact map
(GUIDE 2-3), in the layout ../a4_atlas/build_page.py reads (<out_dir>/<name>_map.json).

  * the chart: the domain as a regular tetrahedron, b / sum(b) barycentric (b is linear in x = W b, so mirrors and
    other great spheres are planes);
  * walls: every face symmap.sphere found to be a wall, meshed inside its exact loop (a4_faces.tri_face: no point added
    on the rim, inner points put on the surface); a wall's pieces are its faces' meshes joined where they share rim
    points; its sides are the regions sphere read beside it;
  * shells: a region's shell is the wall faces with the region on one side (never a face of the domain as such);
  * lines: the arcs reading a line shape, each stored once; points: the map points reading a point shape;
  * edges: the arcs where two walls meet with no named line there (drawn dashed);
  * types: each shape's name from the definition's atlas (shapes()) and the community list, its hull read at its seed;
    bounds and separates from the map's geometry (GUIDE 3.6);
  * seeds: a region's at the domain's centre point of equal betas (the deepest point when the region fills the
    domain; else its pieces' deepest face side point), a wall's at its largest face's deepest point, a line's at its
    arc's middle, a point at itself. Every one is read again and must read its shape.

    python -m symmap <name> view
"""
from __future__ import annotations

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
    """The domain drawn as a regular tetrahedron: b / sum(b) as barycentric coordinates of its corners. The map is
    projective in x (b is linear in x), so every great sphere, a mirror among them, is a flat plane here, as in the
    gnomonic chart; but a domain whose corners are far from even (the polyhedral prisms': three corners at h = 0
    close together, the fourth at the pole) is not drawn as a sliver."""

    def __init__(self, Wf, size=0.47):
        self.V = size * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)

    def __call__(self, b):
        b = np.asarray(b, float)
        return (b / b.sum()) @ self.V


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
    pieces = {}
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

    def seed_of(key):
        if kind[key] == "region":
            b = 1.0 / np.diag(M)
            return b / b.sum()
        if kind[key] == "wall":
            best = max((fi for (_i, fi, rf, _a, _b) in X["walls"] if rf == key),
                       key=lambda fi: len(faces[fi]["loop"]))
            return np.asarray(sh["pts"][best], float)
        if kind[key] == "line":
            p = np.asarray(line_arcs[key][0]["pts"], float)
            return p[len(p) // 2]
        return np.asarray(ARC["points"][int(next(pi for pi, k in preads.items() if k == key))], float)

    types, examples = [], []
    order = {"region": 0, "wall": 1, "line": 2, "point": 3}
    for key in sorted(kind, key=lambda k: (order[kind[k]], ident[k])):
        b = seed_of(key)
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
        npieces = pieces.get(key, len(line_arcs.get(key, [])) or 1)
        dims = {"region": 3, "wall": 2, "line": 1, "point": 0}[kind[key]]
        example = {"region": "central seed (equal distances to the four mirrors)",
                   "wall": "the deepest point of its face", "line": "the middle of its arc",
                   "point": "the point"}[kind[key]]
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
        examples.append({"id": ident[key], "q": r(chart(b)), "beta": beta_text(b), "seed": seed_text(b)})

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
