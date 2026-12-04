"""The 3-sphere maps of the H4 symmetries with flat walls on the H4 chamber (h4_map_<group>.json), for the H4 domain
viewer (../a4_atlas/build_page.py h4), laid out as the F4 maps (../f4_atlas/f4_map.py).

The domain is the chamber of [5,3,3]: seeds beta >= 0, beta_k the distance to the k-th mirror (in the order of
../hyic_atlas/group.py; the generator's Coordinates mode takes s = R^-1 beta, R = fundamental_chamber_roots("h4")),
drawn in the gnomonic chart at the chamber's centre. Everything is exact: the chamber's fifteen faces lie on the four
mirrors beta_k = 0, so each shape is a face of the chamber, drawn with its exact corners.

  * hyic [5,3,3] (14400): the fifteen faces, the Wythoffian polychora of the 120-cell family.
  * kihyic [5,3,3]+ (7200): the same faces (on a mirror a seed's rotations give the Wythoffian polychoron), and
    inside one region, snixhi (the snub 600-120).

Each face is read at its centre (../hyic_atlas/group.py, HYIC_SUB) and every seed shown is read again: a seed that
does not give its shape stops the build. Checked against the symmetry: the chamber's faces must read as the fifteen
Wythoffians with their known vertex counts, each face shape once.

    python h4_map.py [hyic kihyic]
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HY = os.path.join(ROOT, "hyic_atlas")
sys.path.insert(0, os.path.join(ROOT, "a4_atlas"))
from a4_map import parse_sig, poly_mesh, r5  # noqa: E402

SUBS = {"hyic": "full", "kihyic": "ki"}
ORDER = {"hyic": 14400, "kihyic": 7200}
SHAPES = json.load(open(os.path.join(HY, "hyic_shapes.json")))["shapes"]
WYTHOFF = {tuple(k + 1 for k, v in enumerate(s["ringed"]) if v): s["name"] for s in SHAPES}
VERTS = {s["name"]: s["vertices"] for s in SHAPES}


def list_names():
    """name -> full name, from the community's list (../pages/hyic_list.txt)."""
    out = {}
    for line in open(os.path.join(ROOT, "pages", "hyic_list.txt"), encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) > 2 and c[0] and c[1] and c[2]:
            out[c[0].lower()] = c[1]
    return out


FULL = list_names()


def frame():
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "src"))
    from four_d_vertex_generator.library import fundamental_chamber_roots
    R = np.asarray(fundamental_chamber_roots("h4"), float)
    Ri = np.linalg.inv(R)
    corners = (Ri @ np.eye(4)).T
    corners /= np.linalg.norm(corners, axis=1)[:, None]
    c = corners.sum(0)
    c /= np.linalg.norm(c)
    z = corners[0] - (corners[0] @ c) * c
    z /= np.linalg.norm(z)
    x = corners[3] - (corners[3] @ c) * c - (corners[3] @ z) * z
    x /= np.linalg.norm(x)
    y = np.linalg.svd(np.vstack([c, z, x]))[2][-1]
    return Ri, c, np.vstack([x, y, z])


RI, C, F = frame()


def seed(beta):
    s = RI @ np.asarray(beta, float)
    return s / np.linalg.norm(s)


def chart(beta):
    s = RI @ np.asarray(beta, float)
    return F @ (s / (s @ C))


def seed_text(beta):
    return ", ".join(f"{v:.12f}" for v in seed(beta))


def beta_text(beta):
    b = np.asarray(beta, float)
    b = b / b.sum() if (b >= -1e-12).all() else b / np.abs(b).sum()
    return "(" + ", ".join(f"{v:.4f}" for v in b) + ")"


def classify(points, sub, tol=1e-9):
    """(signature, key) of each beta, by ../hyic_atlas/group.py under HYIC_SUB = sub."""
    code = ("import json, sys, numpy as np\nimport group as G\nP = json.loads(sys.stdin.read())\n"
            f"print(json.dumps([list(G.label(np.asarray(p, float) / np.sum(p), {tol})) for p in P]))")
    r = subprocess.run([sys.executable, "-c", code], input=json.dumps([[float(v) for v in p] for p in points]),
                       capture_output=True, text=True, cwd=HY, env={**os.environ, "HYIC_SUB": sub}, check=True)
    return json.loads(r.stdout)


def domain():
    V = [chart(e) for e in np.eye(4)]
    faces = [{"loop": [i for i in range(4) if i != k], "name": f"the mirror β{k + 1} = 0", "kind": "mirror", "ids": []}
             for k in range(4)]
    return {"verts": [r5(v) for v in V], "edges": [list(e) for e in itertools.combinations(range(4), 2)], "faces": faces}


def faces_wythoff():
    out = []
    for r in range(1, 5):
        for ring in itertools.combinations(range(4), r):
            pt = [1.0 / r if k in ring else 0.0 for k in range(4)]
            out.append({"dim": r - 1, "signs": tuple(1 if k in ring else 0 for k in range(4)), "point": pt,
                        "corners": [list(np.eye(4)[k]) for k in ring], "ring": tuple(k + 1 for k in ring),
                        "lies_on": [f"β{k + 1} = 0" for k in range(4) if k not in ring]})
    return out


def build(group):
    sub, order = SUBS[group], ORDER[group]
    faces = faces_wythoff()
    lab = classify([f["point"] for f in faces], sub)
    for f, (sig, key) in zip(faces, lab):
        f["sig"], f["key"] = sig, key
    # (the check by the symmetry: the faces of the chamber are the fifteen Wythoffians, each read once, with the
    #  vertex counts the hyic atlas gives; under kihyic the region is the snub, half gidpixhi's count)
    for f in faces:
        nm = WYTHOFF[f["ring"]]
        n = int(f["sig"].split(":")[0])
        want = VERTS[nm] // 2 if (group == "kihyic" and f["dim"] == 3) else VERTS[nm]
        if n != want:
            raise SystemExit(f"{group}: the face {f['ring']} reads {n} vertices, {nm} has {want}")
    keys = Counter(f["key"] for f in faces)
    if max(keys.values()) > 1:
        raise SystemExit(f"{group}: two faces read the same shape: {keys}")
    names = {f["key"]: ("snixhi" if group == "kihyic" and f["dim"] == 3 else WYTHOFF[f["ring"]]) for f in faces}
    DIM = {0: "point", 1: "line", 2: "wall", 3: "region"}
    types = []
    for f in faces:
        nm = names[f["key"]]
        p = parse_sig(f["sig"]) or {}
        full = FULL.get(nm, "")
        if group == "kihyic" and f["dim"] == 3:
            full = FULL.get("snixhi", "Snub 600-120")
        types.append({"id": nm, "name": full, "dim": DIM[f["dim"]], "group": DIM[f["dim"]] + "s", "key": f["key"],
                      "sig": f["sig"], **p, "pieces": 1, "degrees": f["dim"],
                      "locus": ("on " + " and ".join(f["lies_on"])) if f["lies_on"] and len(f["lies_on"]) <= 2 and f["dim"] > 0 else "",
                      "symbol": "circle" if p.get("vertices") == order else "diamond",
                      "mirrors": [k for k in range(4) if f["signs"][k] == 0]})
    tid = {t["key"]: t["id"] for t in types}
    walls, lines, points = [], [], []
    for f in faces:
        t = tid[f["key"]]
        Q = [chart(np.asarray(c, float)) for c in f["corners"]]
        if f["dim"] == 2:
            P, tri = poly_mesh(Q)
            walls.append({"id": t, "verts": [r5(q) for q in P], "faces": tri})
        elif f["dim"] == 1:
            lines.append({"id": t, "pts": [r5(q) for q in Q]})       # (an edge of the chamber, corner to corner)
        elif f["dim"] == 0:
            b = np.asarray(f["point"], float)
            points.append({"id": t, "q": r5(chart(b)), "beta": beta_text(b), "seed": seed_text(b)})

    def under(f, g):
        return g["dim"] < f["dim"] and all((a == 0 and b == 0) or (a != 0 and b in (0, a))
                                           for a, b in zip(f["signs"], g["signs"]))
    order_ = {"region": 0, "wall": 1, "line": 2, "point": 3}
    dim_of = {t["id"]: t["dim"] for t in types}
    for t in types:
        f = next(f for f in faces if f["key"] == t["key"])
        t["bounds"] = sorted((tid[g["key"]] for g in faces if under(f, g)), key=lambda i: (order_[dim_of[i]], i))
    for t in types:
        t["separates"] = sorted(u["id"] for u in types if t["id"] in u["bounds"] and u["degrees"] == t["degrees"] + 1)
    # example seeds: points, lines and walls at their uniform seed (the ringed nodes equal: all edges equal), the
    # region at its central seed (the deepest point of the chamber, the hyic atlas's); each read again
    cen = {s["name"]: s["central"] for s in SHAPES}
    ex, how = {}, {}
    for t, f in zip(types, faces):
        if t["dim"] == "region":
            ex[t["id"]] = np.asarray(cen["gidpixhi"], float)
            how[t["id"]] = "central"
        else:
            ex[t["id"]] = np.array([1.0 if k + 1 in f["ring"] else 0.0 for k in range(4)])
            how[t["id"]] = "uniform"
    chk = classify([ex[t["id"]] for t in types], sub)
    examples = []
    for t, (_, k) in zip(types, chk):
        if k != t["key"]:
            raise SystemExit(f"{group}: the example seed of {t['id']} is not the shape")
        b = ex[t["id"]]
        examples.append({"id": t["id"], "q": r5(chart(b)), "beta": beta_text(b), "seed": seed_text(b)})
        t["seed"], t["beta"] = seed_text(b), beta_text(b)
        t["example"] = ("the point" if t["dim"] == "point" else
                        "central seed (the deepest point of the region)" if how[t["id"]] == "central" else
                        "uniform seed (all edges equal)")
    # the region's shell: the chamber's four faces (the region fills the chamber)
    shells = {}
    for t in types:
        if t["dim"] != "region":
            continue
        sh = {"verts": [], "faces": [], "edges": []}
        for w in walls:
            o = len(sh["verts"])
            sh["verts"] += w["verts"]
            sh["faces"] += [[a + o, b + o, c + o] for a, b, c in w["faces"]]
        D = domain()
        sh["edges"] = [[D["verts"][a], D["verts"][b]] for a, b in D["edges"]]
        shells[t["id"]] = sh
    for t in types:
        t["where"] = t["dim"]
    types.sort(key=lambda t: (order_[t["dim"]], -(t.get("vertices") or 0), t["id"]))
    out = {"group": group, "order": order, "domain": domain(), "types": types, "walls": walls, "lines": lines,
           "points": points, "examples": examples, "shells": shells, "exact": True}
    path = os.path.join(HERE, f"h4_map_{group}.json")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"{path}: {len(types)} shapes ({dict(Counter(t['dim'] for t in types))}), {len(walls)} walls, "
          f"{len(lines)} lines, {len(points)} points, {len(examples)} example seeds; "
          f"unnamed: {[t['id'] for t in types if not t['name']]}")


if __name__ == "__main__":
    for g in sys.argv[1:] or ["hyic", "kihyic"]:
        build(g)
