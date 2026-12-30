"""The duo families' viewer maps (<kind>_<p>_<q>_<group>_map.json, in the layout of the prism maps that
../a4_atlas/build_page.py reads), one per group of families.json.

Each map is the normalising reflections' chamber (duomap.chamber): the tetrahedron with corners c1, c1' on circle 1
and c2, c2' on circle 2, drawn in symmap.single's gnomonic chart, where the mirrors are flat. Its shapes are read at
the region, the four faces, the four edges between the circles (polychora), and the two circle edges and four
corners (flat: polygons). certify.py checks, exactly, that no other wall crosses the chamber or a face: a face is a
wall where its shape differs from the region's, an edge a line where its shape differs from both its faces'.

    python3 build_maps.py [p,q ...]
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import duomap as D                                   # noqa: E402
import families as F                                 # noqa: E402
from symmap.single import Chart                      # noqa: E402
from four_d_vertex_generator import toroidal as T    # noqa: E402

OUT = os.path.join(HERE, "maps")
SUB = "₁₂₃₄"
DIG = 6


def r6(v):
    return [round(float(t), DIG) for t in v]


def turn(f):
    return np.array([np.cos(2 * np.pi * float(f)), np.sin(2 * np.pi * float(f))])


def corners(m1, w1, m2, w2):
    """The chamber's corners as columns: c1 = th m1, c1' = th m1 + w1 (circle 1), c2, c2' (circle 2)."""
    W = np.zeros((4, 4))
    W[:2, 0], W[:2, 1] = turn(m1), turn(m1 + w1)
    W[2:, 2], W[2:, 3] = turn(m2), turn(m2 + w2)
    return W


def betas(W):
    """M = diag(n_k . W_k): the face opposite corner k has unit normal n_k (pointing in); beta = M b scaled to 1."""
    N = []
    for k in range(4):
        others = W[:, [j for j in range(4) if j != k]].T
        n = np.linalg.svd(others)[2][-1]
        N.append(n if n @ W[:, k] > 0 else -n)
    return np.array([N[k] @ W[:, k] for k in range(4)])


def polygon(g, b):
    """A seed whose orbit spans a plane: the polygon (its vertex count)."""
    V, _ = g.orbit(b)
    sv = np.linalg.svd(V, compute_uv=False)
    if (sv > 1e-9 * sv[0]).sum() == 2:
        n = len(V)
        return {"id": f"{n}-gon", "name": f"{n}-gon" if n > 2 else "dyad", "key": f"flat-gon{n}",
                "signature": f"{n}: flat polygon", "vertices": n, "dim": 2}
    return None


def read(g, b):
    d = g.describe(b)
    if d is not None:
        return {"poly": True, "key": d["key"], "sig": d["signature"], "d": d}
    f = g.flat_describe(b) or polygon(g, b)
    if f is None:
        return {"poly": False, "key": "none", "sig": "nothing"}
    return {"poly": False, "key": f["key"], "sig": f["signature"], "d": f}


def fmt_counts(lst, f):
    return " + ".join(f"{n}×{f(x)}" for n, x in lst)


def build(kind, p, q, gr):
    G = F.closure([(tuple(map(tuple, A)), (Fr(t[0]), Fr(t[1]))) for A, t in gr["gens"]]) if gr.get("gens") else \
        F.closure(T.CLASSES[gr["key"]].build(*gr["params"]))
    (m1, w1), (m2, w2), ab = D.chamber(G, p, q)
    free = [ab[0] >= 2 * 4 * D.lcm(p, q), ab[1] >= 2 * 4 * D.lcm(p, q)]
    if free[0]:
        w1 = Fr(1, 4 * p)              # (no mirror bounds th: the shape does not depend on it; drawn over 1/(4p) turn)
    if free[1]:
        w2 = Fr(1, 4 * q)
    W = corners(m1, w1, m2, w2)
    g = D.group_of(G)
    ok, notes = D.certify(G, g, p, q) if not any(free) else D.certify_free(G, g, p, q, (m1, w1), (m2, w2))
    Mb = betas(W)
    TET = D.tet(w1, w2)                # (the chamber true to shape: its two circle edges 2 sin(pi w), the rest sqrt 2)

    def chart(b):
        """The join chart: a seed x = (r1 e^{i th}, r2 e^{i ps}) at a = (th - m1)/w1, c = (ps - m2)/w2 and
        t = r2^2 / (r1^2 + r2^2) is drawn at (1-t)((1-a) P0 + a P1) + t((1-c) P2 + c P3) in the chamber's own flat tetrahedron (D.tet):
        the chamber's faces (th or ps at a mirror) are its faces and its edges its edges, each exactly."""
        x = W @ np.asarray(b, float)
        r1, r2 = np.hypot(x[0], x[1]), np.hypot(x[2], x[3])
        t = r2 ** 2 / (r1 ** 2 + r2 ** 2)
        a = ((np.arctan2(x[1], x[0]) / (2 * np.pi) - float(m1)) % 1) / float(w1) if r1 > 1e-12 else 0.5
        c = ((np.arctan2(x[3], x[2]) / (2 * np.pi) - float(m2)) % 1) / float(w2) if r2 > 1e-12 else 0.5
        a, c = (0.0 if a > 1.5 else min(a, 1.0)), (0.0 if c > 1.5 else min(c, 1.0))   # (a corner at angle m - 0)
        return (1 - t) * ((1 - a) * TET[0] + a * TET[1]) + t * ((1 - c) * TET[2] + c * TET[3])

    def seed_of(beta):
        b = np.asarray(beta, float) / Mb
        x = W @ b
        return x / np.linalg.norm(x)

    def beta_text(beta):
        bb = np.asarray(beta, float) / sum(beta)
        return "(" + ", ".join(f"{t:.4f}" for t in bb) + ")"

    def q_of(beta):
        return r6(chart(np.asarray(beta, float) / Mb))

    # the places: (dim, corner set, beta at its centre); faces opposite corner k: beta_k = 0
    names_c = ["c₁", "c₁′", "c₂", "c₂′"]
    places = [("region", (0, 1, 2, 3))]
    places += [("wall", tuple(j for j in range(4) if j != k)) for k in range(4)]
    places += [("line", e) for e in ((0, 2), (0, 3), (1, 2), (1, 3))]
    places += [("flatline", (0, 1)), ("flatline", (2, 3))]
    places += [("point", (k,)) for k in range(4)]
    R = {}
    for dim, cs in places:
        beta = [1.0 if k in cs else 0.0 for k in range(4)]
        reads = [read(g, seed_of([bk * (1 + 0.37 * k * (dim == 'region')) for k, bk in enumerate(beta)]))]
        reads.append(read(g, seed_of(beta)))
        R[cs] = (dim, beta, reads)
    # the faces' and edges' shapes, compared with their neighbours'
    key = lambda cs: R[cs][2][1]["key"]          # noqa: E731  (read at the place's centre: equal betas)
    types, walls, lines, points, examples = [], [], [], [], []
    seen = {}

    def add_type(cs, dim, mirrors):
        rd = R[cs][2][1]
        k = rd["key"]
        if k in seen:
            t = seen[k]
            t["mirrors"] = sorted(set(t["mirrors"]) | set(mirrors))
            t["pieces"] += 1
            return t
        d = rd.get("d", {})
        poly = rd["poly"]
        t = {"id": None, "key": k, "example": {"region": "the chamber's centre", "wall": "the face's centre",
                                               "line": "the edge's middle", "point": "the corner",
                                               "flatline": "the edge's middle"}[dim] + " (equal β)", "dim": dim if poly else "flat", "group": dim + "s" if poly else "flat",
             "sig": rd["sig"], "vertices": d.get("vertices"), "seed": ", ".join(f"{v:.12f}" for v in seed_of(R[cs][1])),
             "beta": beta_text(R[cs][1]), "pieces": 1, "mirrors": list(mirrors), "bounds": [], "separates": [],
             "where": dim, "listed": False, "symbol": {"region": "circle", "wall": "square", "line": "diamond",
                                                       "point": "triangle"}.get(dim, "circle")}
        if poly:
            t["cells"] = fmt_counts(d["cells"], lambda x: f"[{x[0]}v{x[1]}f]")
            t["faces"] = fmt_counts(d["faces"], lambda x: f"{x}g")
            t["edges"] = fmt_counts(d["edges"], lambda x: f"{x}")
            t["degrees"] = {"region": 3, "wall": 2, "line": 1, "point": 0}[dim]
        else:
            t["flatDim"] = {"region": 3, "wall": 2, "line": 1, "flatline": 1, "point": 0}[dim]
            t["name"] = d.get("name", "nothing")
            t["fid"] = d.get("id", "flat")
        seen[k] = t
        types.append(t)
        return t

    def loc(cs):
        zero = [k for k in range(4) if k not in cs]
        return "on " + " and ".join(f"β{SUB[k]} = 0" for k in zero) if zero else ""

    reg = add_type((0, 1, 2, 3), "region", [])
    reg["locus"] = ""
    for k in range(4):
        cs = tuple(j for j in range(4) if j != k)
        if key(cs) == reg["key"]:
            continue
        t = add_type(cs, "wall", [k])
        t.setdefault("locus", loc(cs))
        P = [q_of([1.0 if j in cs and j == i else 0.0 for j in range(4)]) for i in cs]
        walls.append({"id": t["key"], "verts": P, "faces": [[0, 1, 2]]})
    for cs in ((0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)):
        faces_k = [tuple(j for j in range(4) if j != k) for k in range(4) if k not in cs]
        if key(cs) in [key(f) for f in faces_k] + [reg["key"]]:
            continue
        t = add_type(cs, "line", [k for k in range(4) if k not in cs])
        t.setdefault("locus", loc(cs))
        P = [q_of([1.0 if j == i else 0.0 for j in range(4)]) for i in cs]
        if t["dim"] != "flat":
            lines.append({"id": t["key"], "pts": P})
        else:
            lines.append({"id": t["key"], "pts": P, "flat": True})
    for k in range(4):
        cs = (k,)
        t = add_type(cs, "point", [j for j in range(4) if j != k])
        t.setdefault("locus", loc(cs))
        points.append({"id": t["key"], "q": q_of([1.0 if j == k else 0.0 for j in range(4)])})
    for t in types:                             # (ids from the shape's arrangement key: one shape, one id on every map;
        if t["dim"] == "flat":                  #  names: names.py, below)
            t["id"] = t.pop("fid").replace("-", "")
        else:
            t["id"] = "x" + t["key"][:6]
            t["name"] = f"{t['vertices']}-vertex isogonal ({t['cells']})"
        t["listed"] = False
    for w in walls + lines + points:
        w["id"] = seen[w["id"]]["id"]
    for t in types:
        examples.append({"id": t["id"], "q": q_of([float(x) for x in t["beta"][1:-1].split(", ")]),
                         "beta": t["beta"], "seed": t["seed"]})
    dom = {"verts": [q_of([1.0 if j == k else 0.0 for j in range(4)]) for k in range(4)],
           "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
           "faces": [{"loop": [j for j in range(4) if j != k],
                      "name": f"the mirror β{SUB[k]} = 0 ("
                              + (f"θ = {m1 + w1 if k == 0 else m1} turn" if k < 2 else f"ψ = {m2 + w2 if k == 2 else m2} turn")
                              + ")", "kind": "mirror", "ids": []} for k in range(4)]}
    shells = {reg["id"]: {"verts": dom["verts"], "faces": [f["loop"] for f in dom["faces"]], "edges": []}}
    name = f"{kind}_{p}_{q}_{gr['key']}_{'_'.join(map(str, gr['params']))}"
    out = {"group": name, "order": len(G), "domain": dom, "types": types, "walls": walls, "lines": lines,
           "points": points, "examples": examples, "generator": T.toroidal_name(gr["key"], *gr["params"]),
           "edges": [], "shells": shells,
           "duo": {"kind": kind, "p": p, "q": q, "key": gr["key"], "params": gr["params"], "bowers": gr["bowers"],
                   "index": gr["index"], "chamber": [[str(m1), str(w1)], [str(m2), str(w2)]], "free": free,
                   "certified": ok, "certificate": notes}}
    import names as NM                          # (the shapes' names, from their vertices on the torus)
    NM.name_types(out, G)
    NM.assign_ids(out)                          # (ids: the short names, from shortids.json)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, name + "_map.json"), "w"), ensure_ascii=False, indent=0)
    return out


if __name__ == "__main__":
    fams = json.load(open(os.path.join(HERE, "families.json"))) if os.path.exists(os.path.join(HERE, "families.json")) \
        else None
    pairs = [tuple(map(int, a.split(","))) for a in sys.argv[1:]]
    for kind in ("duoprism", "duoantiprism"):
        for p, q in pairs:
            fam = next((f for f in fams or [] if (f["kind"], f["p"], f["q"]) == (kind, p, q)), None) or \
                F.family(kind, p, q)
            for gr in fam["groups"]:
                if gr.get("belongs"):          # (the duoantiprism family's group: built there; reassign.py)
                    continue
                if any(k in gr["key"] for k in ("swap", "p4")):
                    print(kind, p, q, gr["key"], gr["params"], "(swap group: its map needs r too; later)")
                    continue
                m = build(kind, p, q, gr)
                print(kind, p, q, gr["key"], gr["params"], gr["bowers"], "certified" if m["duo"]["certified"] else
                      "NOT CERTIFIED", [(t["dim"], t["sig"][:40]) for t in m["types"]], flush=True)
