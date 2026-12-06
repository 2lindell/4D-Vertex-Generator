"""Ixitic's exact map on the 3-sphere: its ten sheets' exact faces (../a4_atlas: a4_curves, a4_arcs, a4_exactmap with
group ixitic<i>) read, glued across the H4 chamber's mirrors, and checked by the symmetry.

The sphere modulo ixitic is ten H4 chambers g_i C (../hyic_atlas/group.py sheet_cosets); sheet i is the chamber C under
the conjugate g_i^-1 (ixitic) g_i. A point y on C's mirror k, seen from sheet i, is the point g_i y; beyond the mirror
lies g_i r_k C = e g_j C (e in ixitic, j = sigma[k][i], ../hyic_atlas/ixitic_sheet_glue.json), and the point beyond,
brought back by e, is y again, approached from inside C on sheet j. So the face of sheet i on mirror k is the face of
sheet j on mirror k, the same points of the sphere:

  * the check by the symmetry: every face on a mirror of sheet i has its twin on sheet sigma[k][i], with the same loop
    (its arcs, exact on both sheets independently) and the same reading;
  * the gluing: a mirror face that is no wall joins the piece inside it on sheet i to the piece inside it on sheet j.

On each sheet the arrangement's pieces are named by their signs on every surface (as f4_signmap); each piece is read at
points just off two of its faces (they must agree: a piece is one region), each face at its deepest point (one reading).
A face is a wall where its reading is not its pieces' region; otherwise it joins them. Regions on the sphere are the
pieces joined across faces that are no wall, mirror faces included; each must read one shape.

    python ixitic_exact.py [sheets]     -> exact/ixitic_exact.json (checks, regions, walls), exact/ixitic_exact.pkl
Readings are kept in exact/ixitic_reads_<i>.pkl, so a stopped run goes on where it was.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A4 = os.path.join(ROOT, "a4_atlas")
HY = os.path.join(ROOT, "hyic_atlas")
OUT = os.path.join(HERE, "exact")
sys.path.insert(0, A4)
from a4_facepoint import face_point  # noqa: E402

MIRRORS = (0, 1, 2, 3)
EPS = 2e-6          # (a side point: this far off the face, along the surface's gradient in the slice sum(beta) = 1)


class Reader:
    """Exact readings of one sheet, kept on disk (point rounded to 12 digits -> key)."""

    def __init__(self, sheet, SP):
        self.SP, self.path = SP, os.path.join(OUT, f"ixitic_reads_{sheet}.pkl")
        try:
            self.cache = pickle.load(open(self.path, "rb"))
        except (FileNotFoundError, EOFError):
            self.cache = {}

    def read(self, pts):
        keys = [tuple(np.round(np.asarray(p, float), 12)) for p in pts]
        todo = sorted({k for k in keys if k not in self.cache})
        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            for k, r in zip(chunk, self.SP.classify([list(c) for c in chunk])):
                self.cache[k] = r
            os.makedirs(OUT, exist_ok=True)
            pickle.dump(self.cache, open(self.path, "wb"))
        return [self.cache[k] for k in keys]


def sheet_map(i):
    """One sheet: its faces, each face's reading and side pieces, each piece's region."""
    import exactspec
    SP = exactspec.get(f"ixitic{i}")
    B = exactspec.B
    X = pickle.load(open(os.path.join(A4, f"a4_exactmap_ixitic{i}.pkl"), "rb"))
    faces = X["faces"]
    nS = len(SP.exprs)
    fns = [sp.lambdify([B], e, "numpy") for e in SP.exprs]
    grads = [[sp.lambdify([B], sp.diff(e, b), "numpy") for b in B] for e in SP.exprs]
    one = np.ones(4) / 2.0

    def grad(k, y):
        g = np.array([float(f(y)) for f in grads[k]])
        return g - (g @ one) * one                      # (in the slice sum(beta) = 1)

    R = Reader(i, SP)
    pts, sides = {}, {}
    for fi, F in enumerate(faces):
        k = F["surface"]
        x = face_point(F, lambda y, k=k: grad(k, y))
        if x is None:
            continue
        pts[fi] = x
        n = grad(k, x)
        n /= np.linalg.norm(n)
        for sd, sgn in ((0, 1), (1, -1)):
            y = x + sgn * EPS * n
            if k in MIRRORS and y[k] < 0:
                continue                                # (beyond the chamber: the glued sheet's)
            v = np.array([float(f(y)) for f in fns])
            sig = tuple(int(np.sign(v[m])) for m in range(len(MIRRORS), nS))
            # (the point the piece is read at: as far in as 1e-3 while it keeps the piece's signs. Read 2e-6 from a
            #  wall the polychoron is so nearly the wall's that the hull can merge its nearly flat faces: the reading
            #  slips to the shape across the wall)
            for t in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
                z = x + sgn * t * n
                if (z >= 0).all() and tuple(int(np.sign(float(fns[m](z)))) for m in range(len(MIRRORS), nS)) == sig:
                    y = z
                    break
            sides[(fi, sd)] = (sig, y)
    # (pieces: by their signs; each read at up to two side points on different faces)
    by_piece = defaultdict(list)
    for (fi, sd), (sig, y) in sides.items():
        by_piece[sig].append((fi, y))
    pieces = sorted(by_piece)
    pid = {s: n for n, s in enumerate(pieces)}
    # (each piece read at side points on different faces until two readings are had: a reading can fail (None), at a
    #  point too near another surface for the hull)
    preads = defaultdict(list)
    for s in pieces:
        tried = set()
        for fi, y in by_piece[s]:
            if fi in tried:
                continue
            tried.add(fi)
            r = R.read([y])[0]
            if r is not None:
                preads[pid[s]].append(r)
            if len(preads[pid[s]]) == 2:
                break
    fr = R.read([pts[fi] for fi in sorted(pts)])
    unread = [pid[s] for s in pieces if not preads.get(pid[s])]
    freads = dict(zip(sorted(pts), fr))
    region = {p: Counter(rs).most_common(1)[0][0] for p, rs in preads.items()}
    split = {p: rs for p, rs in preads.items() if len(set(rs)) > 1}
    side_piece = {fs: pid[sig] for fs, (sig, _) in sides.items()}
    return {"SP": SP, "R": R, "fns": fns, "pid": pid, "faces": faces, "pts": pts, "freads": freads,
            "side_piece": side_piece, "region": region, "split": split, "unread": unread, "npieces": len(pieces),
            "names": SP.names}


def in_mirror_face(F, k, y):
    """Is y (on mirror k) inside face F of that mirror? (the loop and y in the mirror's plane, two coordinates)"""
    from a4_facepoint import _inside
    keep = [m for m in range(4) if m != k][:2]
    L = np.asarray(F["loop"], float)[:, keep]
    if not _inside(L, np.asarray(y, float)[keep]):
        return False
    return not any(_inside(np.asarray(h, float)[:, keep], np.asarray(y, float)[keep]) for h in F.get("holes", []))


def loop_dist(A, Bl):
    from scipy.spatial import cKDTree
    A, Bl = np.asarray(A, float), np.asarray(Bl, float)
    return max(cKDTree(Bl).query(A)[0].max(), cKDTree(A).query(Bl)[0].max())


def main(sheets):
    sigma = json.load(open(os.path.join(HY, "ixitic_sheet_glue.json")))["sigma"]
    S = {}
    for i in sheets:
        S[i] = sheet_map(i)
        s = S[i]
        print(f"sheet {i}: {len(s['faces'])} faces, {s['npieces']} pieces, {len(set(s['region'].values()))} regions read"
              + (f"; {len(s['split'])} pieces read as two shapes" if s["split"] else ""), flush=True)
    report = defaultdict(list)
    # (every node: (sheet, piece); union across faces that are no wall)
    par = {}

    def find(a):
        par.setdefault(a, a)
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def union(a, b):
        par[find(a)] = find(b)
    walls = []                                          # (sheet, face, wall key, its two pieces' regions)
    for i, s in S.items():
        for p in s["region"]:
            find((i, p))
        for fi in s["pts"]:
            F = s["faces"][fi]
            k = F["surface"]
            a, b = s["side_piece"].get((fi, 0)), s["side_piece"].get((fi, 1))
            inner = [p for p in (a, b) if p is not None]
            if k in MIRRORS:
                continue                                # (glued below)
            if len(inner) != 2:
                report["inner faces without two sides"].append((i, fi))
                continue
            ra, rb, rf = s["region"].get(a), s["region"].get(b), s["freads"][fi]
            if rf == ra == rb:
                union((i, a), (i, b))
            else:
                walls.append((i, fi, rf, ra, rb))
    # (the mirrors: a face of sheet i on mirror k is the same points of the sphere as sheet j's mirror k there,
    #  j = sigma[k][i]. The check by the symmetry: sheet j's face holding the face's point reads the same shape (so the
    #  two sheets' walls meet the mirror alike). The gluing: the piece inside sheet i at the face joins the piece
    #  inside sheet j at the same point, unless the face is a wall)
    for i, s in S.items():
        for fi in s["pts"]:
            k = s["faces"][fi]["surface"]
            if k not in MIRRORS:
                continue
            j = sigma[k][i]
            if j not in S:
                continue
            t = S[j]
            y = s["pts"][fi]
            host = [g for g in t["pts"] if t["faces"][g]["surface"] == k and in_mirror_face(t["faces"][g], k, y)]
            if len(host) != 1:
                report["mirror face points in no face (or two) of the glued sheet (sheet, face, mirror, sheet)"].append(
                    (i, fi, k, j, len(host)))
            elif t["freads"][host[0]] != s["freads"][fi]:
                report["mirror faces whose glued face reads another shape (sheet, face, sheet, face)"].append(
                    (i, fi, j, host[0]))
            n = -np.ones(4) / 3.0
            n[k] = 1.0                                  # (into the chamber, in the slice sum(beta) = 1)
            z = y + EPS * n / np.linalg.norm(n)
            sig = tuple(int(np.sign(float(f(z)))) for f in t["fns"][len(MIRRORS):])
            b = t["pid"].get(sig)
            a = next((p for p in (s["side_piece"].get((fi, 0)), s["side_piece"].get((fi, 1))) if p is not None), None)
            if a is None or b is None:
                report["mirror faces with no piece found on a side (sheet, face, sheet)"].append((i, fi, j))
                continue
            ra, rb, rf = s["region"].get(a), t["region"].get(b), s["freads"][fi]
            if rf == ra == rb:
                union((i, a), (j, b))
            else:
                walls.append((i, fi, rf, ra, rb))
    # (regions on the sphere: the components, each one shape)
    comps = defaultdict(list)
    for node in list(par):
        comps[find(node)].append(node)
    vols = []
    for nodes in comps.values():
        keys = Counter(S[i]["region"][p] for i, p in nodes)
        if len(keys) > 1:
            report["region volumes reading two shapes"].append({k: n for k, n in keys.items()})
        vols.append({"key": keys.most_common(1)[0][0], "pieces": [[int(i), int(p)] for i, p in nodes],
                     "sheets": sorted({int(i) for i, _ in nodes})})
    for i, s in S.items():
        if s["unread"]:
            report["pieces no reading reached (sheet: pieces)"].append((i, s["unread"]))
        if s["split"]:
            report["pieces read as two shapes (sheet: count)"].append((i, len(s["split"])))
    wall_keys = Counter(w[2] for w in walls)
    region_keys = Counter(v["key"] for v in vols)
    out = {"sheets": sorted(S), "region volumes": len(vols), "regions": dict(region_keys),
           "walls": {k: n for k, n in wall_keys.items()}, "checks": {k: v[:50] for k, v in report.items()},
           "check counts": {k: len(v) for k, v in report.items()}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "ixitic_exact.json"), "w"), indent=1, default=str)
    pickle.dump({"volumes": vols, "walls": walls, "sigma": sigma,
                 "sheets": {i: {k: v for k, v in s.items() if k not in ("SP", "R", "fns")} for i, s in S.items()}},
                open(os.path.join(OUT, "ixitic_exact.pkl"), "wb"))
    print(f"{len(vols)} region volumes ({len(region_keys)} shapes), {len(walls)} wall faces ({len(wall_keys)} shapes); "
          f"checks: {out['check counts'] or 'all passed'}")


def arc_reads(sheets):
    """Each sheet's arcs (a4_arcs) read once, at the traced point in the middle of each: an arc whose reading is no
    region's or wall's shape of the map is a line's (exact/ixitic_arcs.json: sheet -> arc -> key)."""
    import exactspec
    out = {}
    path = os.path.join(OUT, "ixitic_arcs.json")
    try:
        out = json.load(open(path))
    except (FileNotFoundError, ValueError):
        pass
    for i in sheets:
        if str(i) in out:
            continue
        X = pickle.load(open(os.path.join(A4, f"a4_arcs_ixitic{i}.pkl"), "rb"))
        R = Reader(i, exactspec.get(f"ixitic{i}"))
        mids = [np.asarray(sg["pts"], float)[len(sg["pts"]) // 2] for sg in X["segments"]]
        keys = R.read(mids)
        out[str(i)] = {str(n): k for n, k in enumerate(keys)}
        json.dump(out, open(path, "w"), indent=0)
        print(f"sheet {i}: {len(keys)} arcs read, {len(set(keys))} shapes", flush=True)
    E = json.load(open(os.path.join(OUT, "ixitic_exact.json")))
    known = set(E["regions"]) | set(E["walls"])
    lines = Counter(k for d in out.values() for k in d.values() if k is not None and k not in known)
    print(f"line shapes (arcs reading no region's or wall's shape): {dict(lines)}; unread arcs: "
          f"{sum(k is None for d in out.values() for k in d.values())}")


def point_reads(sheets):
    """Each sheet's points (a4_arcs: where its arcs meet) read: a point whose reading is no region's, wall's or
    line's shape is a point shape (exact/ixitic_points.json: sheet -> point -> key)."""
    import exactspec
    out = {}
    path = os.path.join(OUT, "ixitic_points.json")
    try:
        out = json.load(open(path))
    except (FileNotFoundError, ValueError):
        pass
    for i in sheets:
        if str(i) in out:
            continue
        X = pickle.load(open(os.path.join(A4, f"a4_arcs_ixitic{i}.pkl"), "rb"))
        R = Reader(i, exactspec.get(f"ixitic{i}"))
        keys = R.read([np.asarray(q, float) for q in X["points"]])
        out[str(i)] = {str(n): k for n, k in enumerate(keys)}
        json.dump(out, open(path, "w"), indent=0)
        print(f"sheet {i}: {len(keys)} points read, {len(set(keys))} shapes", flush=True)
    E = json.load(open(os.path.join(OUT, "ixitic_exact.json")))
    A = json.load(open(os.path.join(OUT, "ixitic_arcs.json")))
    known = set(E["regions"]) | set(E["walls"]) | {k for d in A.values() for k in d.values() if k}
    pts = Counter(k for d in out.values() for k in d.values() if k is not None and k not in known)
    print(f"point shapes (points reading no region's, wall's or line's shape): {dict(pts)}; unread points: "
          f"{sum(k is None for d in out.values() for k in d.values())}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["arcs"]:
        arc_reads([int(a) for a in sys.argv[2:]] or list(range(10)))
        raise SystemExit
    if sys.argv[1:2] == ["points"]:
        point_reads([int(a) for a in sys.argv[2:]] or list(range(10)))
        raise SystemExit
    main([int(a) for a in sys.argv[1:]] or list(range(10)))
