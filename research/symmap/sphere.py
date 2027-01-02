"""The map on the 3-sphere from the sheets' exact faces (GUIDE 1.6-1.7): pieces by sign, readings, walls, regions,
the gluing across the sheets' faces, the checks by the symmetry, then the lines (arcs) and points.

  * pieces: on each sheet a piece of the arrangement is named by its signs on every surface but the domain's faces;
    each side of a face is a piece, found at a side point EPS off the face's deepest point (a4_facepoint), then moved
    in as far as 1e-3 while it keeps the piece's signs (read nearer, the hull can merge nearly flat faces and slip to
    the shape across the wall);
  * readings: each face once, at its deepest point; each piece at side points on two different faces (they must
    agree: a piece is one region; a point that reads nothing is skipped, not counted);
  * walls: a face whose reading is not its pieces' region; a face that is no wall joins its two pieces;
  * the map's edge: a face of the domain with no glue entry is a mirror; it is a wall where it reads other than the
    region beside it (the walls of a mirror group lie in its mirrors), and reads nothing where the polytope is flat;
  * gluing: a face of sheet i on the domain's face k is, by the definition's glue table, the face of sheet j on its
    face k2 holding the point A y. The check by the symmetry: that face reads the same shape. The gluing: the pieces
    inside the two sheets there join unless the face is a wall. A domain face with no glue entry is the map's edge;
  * regions: the components of the pieces joined (union-find over every sheet), each one shape;
  * lines: arcs read once at their middle reading no region's or wall's shape; points: map points reading no region's,
    wall's or line's shape.

    S = definition.load("ixitic"); main(S, sheets); arc_reads(S, sheets); point_reads(S, sheets); kinds(S)
Results: <out_dir>/<name>_exact.json (counts and checks) and .pkl, <name>_arcs.json, <name>_points.json; readings
cached in <name>_reads_<sheet>.pkl, so a stopped run goes on where it was.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import sympy as sp

from .definition import RESEARCH

A4 = os.path.join(RESEARCH, "a4_atlas")
if A4 not in sys.path:
    sys.path.insert(0, A4)
from a4_facepoint import face_point  # noqa: E402

FACES = (0, 1, 2, 3)    # (the domain's faces b_k = 0: the first four surfaces)
EPS = 2e-6              # (a side point: this far off the face, along the surface's gradient in the slice sum b = 1)


class Reader:
    """Exact readings of one sheet, kept on disk (point rounded to 12 digits -> key)."""

    def __init__(self, S, sheet, SP):
        self.SP, self.path = SP, S.out(f"reads_{sheet}", "pkl")
        try:
            self.cache = pickle.load(open(self.path, "rb"))
        except (FileNotFoundError, EOFError):
            self.cache = {}

    def read(self, pts):
        keys = [tuple(np.round(np.asarray(p, float), 12)) for p in pts]
        # (the point itself is read, the rounded one is only its key: a face's point lies on its wall, where the hull
        #  can be that near degenerate -- ixoic's 40 face points reading nothing read one shape each, unrounded, and
        #  nothing at every tolerance when rounded to 12 digits, 1e-13 off the wall)
        self.orig = {k: [float(v) for v in np.asarray(p, float)] for k, p in zip(keys, pts)}
        tried = self.cache.setdefault("__tried__" if READ_TOLS == (1e-7, 1e-8, 1e-9) else
                                      f"__tried_{READ_TOLS[-1]:g}_{READ_ROUND}__", set())
        # (a point reading nothing at the first tolerance is read again at the next ones: on ixoic's 2880-vertex hulls
        #  near-coplanar cells made 1e-7 call the hull ambiguous at ~1000 faces' points, which 1e-9 reads (the A4
        #  pipeline's own tolerance). A point read at every tolerance is listed in "__tried__" and kept as it is)
        for t, tol in enumerate(READ_TOLS):
            if t == 0:
                todo = sorted({k for k in keys if k not in self.cache})
            else:
                todo = sorted({k for k in keys if self.cache.get(k) is None and k not in tried})
            if todo:
                self._read(todo, tol)
        new = {k for k in keys if self.cache.get(k) is None and k not in tried}
        if new:
            tried |= new
            pickle.dump(self.cache, open(self.path + ".tmp", "wb"))
            os.replace(self.path + ".tmp", self.path)
        return [self.cache[k] for k in keys]

    def _read(self, todo, tol):
        # (read by SYMMAP_PROCS worker processes (4 by default) where there are many: a reading takes the orbit's
        #  hull, 3 s on ixoic's 2880 points, and a sheet needs one per face and two per piece. The cache stays here,
        #  written after each chunk)
        procs = int(os.environ.get("SYMMAP_PROCS", "4"))
        pool = None
        if procs > 1 and len(todo) > 8:
            import multiprocessing as mp
            global _CLS
            _CLS = self.SP.classify
            pool = mp.get_context("fork").Pool(procs)
        try:
            for i in range(0, len(todo), 64):
                chunk = todo[i:i + 64]
                rs = (pool.map(_classify_one, [(self.orig.get(c, list(c)), tol) for c in chunk], chunksize=1)
                      if pool is not None else self.SP.classify([self.orig.get(c, list(c)) for c in chunk], tol=tol))
                for k, r in zip(chunk, rs):
                    self.cache[k] = r
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                pickle.dump(self.cache, open(self.path + ".tmp", "wb"))
                os.replace(self.path + ".tmp", self.path)
        finally:
            if pool is not None:
                pool.close()
                pool.join()


_CLS = None
READ_TOLS = (1e-7, 1e-8, 1e-9, 1e-10, 1e-11)
# (round 3, Jan 1 2027: the points read unrounded -- round 2 read the rounded keys again, and nothing again)
# (a new READ_ROUND reads every point that read nothing once more: on Jan 1 2027 all 40 such points of ixoic's ten
#  caches, tried at the five tolerances on Dec 21, read one shape at 1e-7 -- a hull that failed then (the reading takes
#  any error as no shape) was kept as nothing for good; they were 38 faces reading nothing, 29 between two regions)
READ_ROUND = 3
# (1e-10 and 1e-11 added Dec 21: ixoic points 1e-3 off a chamber mirror read nothing at 1e-9 and read one shape at
#  1e-11 and 1e-12; they made pieces "read as two shapes" and faces "read nothing". Points tried at the old three
#  tolerances only are read again at all of them: "__tried__" is kept per tolerance list)


def _classify_one(a):
    pt, tol = a
    return _CLS([pt], tol=tol)[0]


def _spec(S, i):
    import exactspec
    return exactspec.get(S.sheets[i])


def _load_pkl(path):
    """A pickle, or its gzipped copy, or that copy split into parts <path>.gz.part0, .part1, ... (kept in git where
    the pickle, or even its gzipped copy, is over GitHub's 100 MB file limit: ixoic sheet 9's faces, 125 MB gzipped)."""
    import gzip
    import os
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    if os.path.exists(path + ".gz"):
        return pickle.load(gzip.open(path + ".gz", "rb"))
    parts, k = [], 0
    while os.path.exists(f"{path}.gz.part{k}"):
        parts.append(open(f"{path}.gz.part{k}", "rb").read())
        k += 1
    if not parts:
        raise FileNotFoundError(path)
    return pickle.loads(gzip.decompress(b"".join(parts)))


def _exactmap(S, i):
    from datapath import DP
    return _load_pkl(DP(f"a4_exactmap_{S.sheets[i]}.pkl"))


def _arcs(S, i):
    from datapath import DP
    return _load_pkl(DP(f"a4_arcs_{S.sheets[i]}.pkl"))


def sheet_map(S, i):
    """One sheet: its faces, each face's reading and side pieces, each piece's region."""
    import exactspec
    SP = _spec(S, i)
    B = exactspec.B
    faces = _exactmap(S, i)["faces"]
    nS = len(SP.exprs)
    fns = [sp.lambdify([B], e, "numpy") for e in SP.exprs]
    grads = [[sp.lambdify([B], sp.diff(e, b), "numpy") for b in B] for e in SP.exprs]
    one = np.ones(4) / 2.0

    def grad(k, y):
        g = np.array([float(f(y)) for f in grads[k]])
        return g - (g @ one) * one                      # (in the slice sum(b) = 1)

    R = Reader(S, i, SP)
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
            if k in FACES and y[k] < 0:
                continue                                # (beyond the domain: the glued sheet's)
            v = np.array([float(f(y)) for f in fns])
            sig = tuple(int(np.sign(v[m])) for m in range(len(FACES), nS))
            for t in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
                z = x + sgn * t * n
                if (z >= 0).all() and tuple(int(np.sign(float(fns[m](z)))) for m in range(len(FACES), nS)) == sig:
                    y = z
                    break
            sides[(fi, sd)] = (sig, y)
    by_piece = defaultdict(list)
    for (fi, sd), (sig, y) in sides.items():
        by_piece[sig].append((fi, y))
    pieces = sorted(by_piece)
    pid = {s: n for n, s in enumerate(pieces)}
    preads = defaultdict(list)
    # (each piece's first two sides on distinct faces read together first, in parallel: the loop below then finds
    #  them read and reads further sides only where one read nothing)
    first = []
    for s in pieces:
        seen_f = []
        for fi, y in by_piece[s]:
            if fi not in seen_f:
                seen_f.append(fi)
                first.append(y)
            if len(seen_f) == 2:
                break
    R.read(first)
    # (then each piece reads its sides in order, one face each, until two read something: done in rounds, one
    #  side per unfinished piece per round, so the pool reads them together; the same readings as piece by piece)
    # (a side point close to its face reading the face's own shape may be the wall's reading, not the piece's (near,
    #  below): held back, and kept only where the shape is a region's, one some side point farther off reads on this
    #  sheet. A piece reading only wall shapes that way is left unread, part of the wall. Run 20 had 27 volumes of one
    #  or two faces each reading a wall's shape so; run 21's first try, holding back every such reading, left 700
    #  thin pieces of genuine regions unread)
    fr = R.read([pts[fi] for fi in sorted(pts)])
    freads = dict(zip(sorted(pts), fr))

    def near(fi, y, r):
        """a side point that had to stay within 1e-5 of its face (the piece is thinner there) reading the face's own
        shape. (A face that is no wall reads its region's shape too.)"""
        return r == freads.get(fi) and np.linalg.norm(np.asarray(y, float) - pts[fi]) < 5e-6
    held = defaultdict(list)
    queue = {}
    for s in pieces:
        q, seen_f = [], set()
        for fi, y in by_piece[s]:
            if fi not in seen_f:
                seen_f.add(fi)
                q.append((fi, y))
        queue[s] = q
    live = [s for s in pieces if queue[s]]
    while live:
        fys = [queue[s].pop(0) for s in live]
        rs = R.read([y for _fi, y in fys])
        nxt = []
        for s, (fi, _y), r in zip(live, fys, rs):
            if r is not None and near(fi, _y, r):
                held[pid[s]].append(r)
            elif r is not None:
                preads[pid[s]].append(r)
            if len(preads[pid[s]]) < 2 and queue[s]:
                nxt.append(s)
        live = nxt
    far = {r for rs in preads.values() for r in rs}         # (the region shapes read off the walls)
    for p_, rs in held.items():
        preads[p_].extend(r for r in rs if r in far)

    def leak(fi, y, r):
        return near(fi, y, r) and r not in far
    for s in pieces:
        preads[pid[s]]
    unread = [pid[s] for s in pieces if not preads.get(pid[s])]
    # (a piece none of whose sides read anything is left out here and listed unread: the loop above made it an
    #  empty entry; ixoic sheet 0 has such pieces)
    region = {p: Counter(rs).most_common(1)[0][0] for p, rs in preads.items() if rs}
    split = {p: rs for p, rs in preads.items() if len(set(rs)) > 1}
    side_piece = {fs: pid[sig] for fs, (sig, _) in sides.items()}
    # (a piece is the points of one sign on every surface, and that need not be one region: ixoic's pieces read as
    #  two shapes were two pockets of the same signs, a straight line between their readings crossing a surface and
    #  back (sheet 0's 1420: surface 25; 1677: surfaces 30, 43). Such a piece reads all its sides and is split by
    #  reading: each reading past its most common one a piece of its own (sides reading nothing stay with the most
    #  common). Gluing across a mirror reads the point in such a piece to find its part: "subs")
    subs = {}
    if split:
        by_p = defaultdict(list)
        for fs, (sig, y) in sides.items():
            if pid[sig] in split:
                by_p[pid[sig]].append((fs, y))
        flat = [(p, fs, y) for p, L in by_p.items() for fs, y in L]
        rs = R.read([y for _, _, y in flat])
        nxt = len(pieces)
        # (a part only where two sides or more read it: a pocket is a cell, with two faces at least. Run 18 split off
        #  every other reading, and 8 parts of one side each read a wall's shape -- a side's point beside another
        #  wall -- making volumes of wall shapes)
        # (nor where a side reads its own face's shape: its point, 2e-6 off the face, is still on the wall within the
        #  hull's tolerance. Run 19 made 45 volumes of such readings, 4 shapes that way alone: ixoic sheet 0, face
        #  2673 reads 6ddb431fa5d3 itself and 1e-6 off on both sides, the regions either side 3e-6 off and beyond)
        rs = [None if r is not None and leak(fs[0], _y, r) else r for (_p, fs, _y), r in zip(flat, rs)]
        faces_of = defaultdict(set)
        for (p, fs, _), r in zip(flat, rs):
            faces_of[(p, r)].add(fs[0])
        for (p, fs, _), r in zip(flat, rs):
            if r is None or r == region[p] or len(faces_of[(p, r)]) < 2:
                continue
            sub = subs.setdefault(p, {region[p]: p})
            if r not in sub:
                sub[r] = nxt
                region[nxt] = r
                nxt += 1
            side_piece[fs] = sub[r]
    return {"SP": SP, "R": R, "fns": fns, "pid": pid, "faces": faces, "pts": pts, "freads": freads,
            "side_piece": side_piece, "region": region, "split": split, "subs": subs, "unread": unread,
            "npieces": len(pieces),
            "names": SP.names}


def in_face(F, k, y, segments=None):
    """Is y (on the domain's face k) inside face F lying in that face? (two coordinates of the face's plane)
    segments: the sheet's map segments; the outline is then the face's cycle of whole traced segments. The stored
    "loop" is thinned, and on ixoic a sliver face 5e-4 wide between two curves meeting at both ends took in points
    up to 0.02 outside it: 8 of the 19 glued faces reading another shape were glued to a wrong face that way."""
    from a4_facepoint import _inside
    keep = [m for m in range(4) if m != k][:2]
    if segments is not None and F.get("cycle"):
        P = []
        for sg, fw in F["cycle"]:
            Q = np.asarray(segments[sg]["pts"], float)
            P.extend((Q if fw else Q[::-1])[:-1])
        L = np.asarray(P)[:, keep]
    else:
        L = np.asarray(F["loop"], float)[:, keep]
    if not _inside(L, np.asarray(y, float)[keep]):
        return False
    return not any(_inside(np.asarray(h, float)[:, keep], np.asarray(y, float)[keep]) for h in F.get("holes", []))


def main(S, sheets=None):
    sheets = list(range(len(S.sheets))) if sheets is None else list(sheets)
    bad = S.check()
    if bad:
        raise ValueError("the definition's glue table: " + "; ".join(bad))
    T = {}
    for i in sheets:
        T[i] = sheet_map(S, i)
        s = T[i]
        print(f"sheet {i}: {len(s['faces'])} faces, {s['npieces']} pieces, {len(set(s['region'].values()))} regions read"
              + (f"; {len(s['split'])} pieces read as two shapes" if s["split"] else ""), flush=True)
    report = defaultdict(list)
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
    SEGS = {}                                           # (each glued sheet's map segments, for whole face outlines)
    for i, s in T.items():
        for p in s["region"]:
            find((i, p))
        for fi in s["pts"]:
            k = s["faces"][fi]["surface"]
            if k in FACES:
                continue                                # (glued below)
            a, b = s["side_piece"].get((fi, 0)), s["side_piece"].get((fi, 1))
            if a is None or b is None:
                report["inner faces without two sides"].append((i, fi))
                continue
            ra, rb, rf = s["region"].get(a), s["region"].get(b), s["freads"][fi]
            if rf is None:                              # (a face whose sample point reads nothing, e.g. one almost
                report["faces reading nothing (sheet, face)"].append((i, fi))    # on a chamber corner: no wall)
                rf = ra if ra == rb else None
                if rf is None:
                    report["faces reading nothing between two regions (sheet, face)"].append((i, fi))
            if rf is not None and rf == ra == rb:          # (not three Nones: unread pieces either side of a face reading nothing)
                union((i, a), (i, b))
            elif rf is not None:
                walls.append((i, fi, rf, ra, rb))
    for i, s in T.items():
        for fi in s["pts"]:
            k = s["faces"][fi]["surface"]
            if k not in FACES:
                continue
            g = S.glue.get((i, k))
            if g is None:                               # (the map's edge: a mirror of the domain's group. A wall can
                a = next((p for p in (s["side_piece"].get((fi, 0)), s["side_piece"].get((fi, 1)))   # lie in it:
                          if p is not None), None)      # a face reading other than the region beside it)
                ra, rf = s["region"].get(a), s["freads"][fi]
                if rf is None:
                    report["faces of the map's edge reading nothing (flat or degenerate there)"].append((i, fi))
                elif rf != ra:
                    walls.append((i, fi, rf, ra, None))
                continue
            j, k2, A = g
            if j not in T:
                continue
            t = T[j]
            y = s["pts"][fi] if A is None else np.asarray(A, float) @ s["pts"][fi]
            if j not in SEGS:
                SEGS[j] = _exactmap(S, j)["segments"]
            host = [h for h in t["pts"] if t["faces"][h]["surface"] == k2 and in_face(t["faces"][h], k2, y, SEGS[j])]
            if len(host) != 1:
                report["glued face points in no face (or two) of the glued sheet (sheet, face, face k, sheet)"].append(
                    (i, fi, k, j, len(host)))
            elif None in (t["freads"][host[0]], s["freads"][fi]):
                report["faces reading nothing (sheet, face)"].append((i, fi))
            elif t["freads"][host[0]] != s["freads"][fi]:
                report["glued faces reading another shape (sheet, face, sheet, face)"].append((i, fi, j, host[0]))
            n = -np.ones(4) / 3.0
            n[k2] = 1.0                                 # (into sheet j, in the slice sum(b) = 1)
            z = y + EPS * n / np.linalg.norm(n)
            sig = tuple(int(np.sign(float(f(z)))) for f in t["fns"][len(FACES):])
            b = t["pid"].get(sig)
            if b in t.get("subs", {}):                  # (a piece split by reading: the part this point reads)
                b = t["subs"][b].get(t["R"].read([z])[0], b)
            a = next((p for p in (s["side_piece"].get((fi, 0)), s["side_piece"].get((fi, 1))) if p is not None), None)
            if a is None or b is None:
                report["glued faces with no piece found on a side (sheet, face, sheet)"].append((i, fi, j))
                continue
            ra, rb, rf = s["region"].get(a), t["region"].get(b), s["freads"][fi]
            if rf is None:
                rf = ra if ra == rb else None
                if rf is None:
                    report["faces reading nothing between two regions (sheet, face)"].append((i, fi))
            if rf is not None and rf == ra == rb:          # (not three Nones: unread pieces either side of a face reading nothing)
                union((i, a), (j, b))
            elif rf is not None:
                walls.append((i, fi, rf, ra, rb))
    comps = defaultdict(list)
    for node in list(par):
        comps[find(node)].append(node)
    vols = []
    for nodes in comps.values():
        keys = Counter(T[i]["region"][p] for i, p in nodes)
        if len(keys) > 1:
            report["region volumes reading two shapes"].append({k: n for k, n in keys.items()})
        vols.append({"key": keys.most_common(1)[0][0], "pieces": [[int(i), int(p)] for i, p in nodes],
                     "sheets": sorted({int(i) for i, _ in nodes})})
    for i, s in T.items():
        if s["unread"]:
            report["pieces no reading reached (sheet: pieces)"].append((i, s["unread"]))
        if s["split"]:
            report["pieces of one sign read as two shapes, split by reading (sheet: count)"].append(
                (i, len(s["split"])))
    wall_keys = Counter(w[2] for w in walls)
    region_keys = Counter(v["key"] for v in vols)
    out = {"sheets": sorted(T), "region volumes": len(vols), "regions": dict(region_keys),
           "walls": {k: n for k, n in wall_keys.items()}, "checks": {k: v[:50] for k, v in report.items()},
           "check counts": {k: len(v) for k, v in report.items()}}
    os.makedirs(S.out_dir, exist_ok=True)
    json.dump(out, open(S.out("exact"), "w"), indent=1, default=str)
    pickle.dump({"volumes": vols, "walls": walls, "glue": S.glue,
                 "sheets": {i: {k: v for k, v in s.items() if k not in ("SP", "R", "fns")} for i, s in T.items()}},
                open(S.out("exact", "pkl"), "wb"))
    print(f"{len(vols)} region volumes ({len(region_keys)} shapes), {len(walls)} wall faces ({len(wall_keys)} shapes); "
          f"checks: {out['check counts'] or 'all passed'}")
    return out


def _known(S, with_lines=False):
    E = json.load(open(S.out("exact")))
    known = set(E["regions"]) | set(E["walls"])
    if with_lines:
        A = json.load(open(S.out("arcs")))
        known |= {k for d in A.values() for k in d.values() if k}
    return known


def _wall_arcs(S, i):
    """Sheet i's arcs where faces of two walls on different surfaces meet, and the points where two such arcs of
    different surface pairs meet: the only places a line or a point shape can be. (Along any other arc the shape is
    its region's or its one wall's: ixoic's 191681 arcs, 3 s a reading, would take some 40 hours; 6404 are such.)"""
    P = _load_pkl(S.out("exact", "pkl"))
    X = _exactmap(S, i)
    F = X["faces"]
    at = defaultdict(set)
    for w in P["walls"]:
        if w[0] == i:
            for sg, _ in F[w[1]]["cycle"]:
                at[sg].add(F[w[1]]["surface"])
    arcs = {sg for sg, ks in at.items() if len(ks) >= 2}
    ends = defaultdict(set)
    for sg in arcs:
        for v in X["segments"][sg]["ends"]:
            ends[v].add(frozenset(X["segments"][sg]["on"]))
    return arcs, {v for v, ons in ends.items() if len(ons) >= 2}


def arc_reads(S, sheets=None):
    """Each sheet's arcs read once, at the traced point in the middle of each: an arc reading no region's or wall's
    shape of the map is a line's (<name>_arcs.json: sheet -> arc -> key)."""
    sheets = list(range(len(S.sheets))) if sheets is None else list(sheets)
    path = S.out("arcs")
    try:
        out = json.load(open(path))
    except (FileNotFoundError, ValueError):
        out = {}
    for i in sheets:
        if str(i) in out:
            continue
        X = _arcs(S, i)
        R = Reader(S, i, _spec(S, i))
        todo = sorted(_wall_arcs(S, i)[0])
        mids = [np.asarray(X["segments"][n]["pts"], float)[len(X["segments"][n]["pts"]) // 2] for n in todo]
        keys = R.read(mids)
        out[str(i)] = {str(n): k for n, k in zip(todo, keys)}
        json.dump(out, open(path, "w"), indent=0)
        print(f"sheet {i}: {len(keys)} arcs read, {len(set(keys))} shapes", flush=True)
    known = _known(S)
    lines = Counter(k for d in out.values() for k in d.values() if k is not None and k not in known)
    print(f"line shapes (arcs reading no region's or wall's shape): {dict(lines)}; unread arcs: "
          f"{sum(k is None for d in out.values() for k in d.values())}")
    return lines


def point_reads(S, sheets=None):
    """Each sheet's points (where its arcs meet) read: a point reading no region's, wall's or line's shape is a point
    shape (<name>_points.json: sheet -> point -> key)."""
    sheets = list(range(len(S.sheets))) if sheets is None else list(sheets)
    path = S.out("points")
    try:
        out = json.load(open(path))
    except (FileNotFoundError, ValueError):
        out = {}
    for i in sheets:
        if str(i) in out:
            continue
        X = _arcs(S, i)
        R = Reader(S, i, _spec(S, i))
        todo = sorted(_wall_arcs(S, i)[1])
        keys = R.read([np.asarray(X["points"][n], float) for n in todo])
        out[str(i)] = {str(n): k for n, k in zip(todo, keys)}
        json.dump(out, open(path, "w"), indent=0)
        print(f"sheet {i}: {len(keys)} points read, {len(set(keys))} shapes", flush=True)
    known = _known(S, with_lines=True)
    pts = Counter(k for d in out.values() for k in d.values() if k is not None and k not in known)
    print(f"point shapes (points reading no region's, wall's or line's shape): {dict(pts)}; unread points: "
          f"{sum(k is None for d in out.values() for k in d.values())}")
    return pts


def kinds(S):
    """Shape key -> its kind on the map (region, wall, line, point): what the map finds, which can differ from the
    atlas's (a seed on a seam between sheets makes a wall of an atlas region). {} before the map is built."""
    try:
        E = json.load(open(S.out("exact")))
    except FileNotFoundError:
        return {}
    out = {}
    for what, kind in (("points", "point"), ("arcs", "line")):
        try:
            D = json.load(open(S.out(what)))
        except FileNotFoundError:
            continue
        out.update({k: kind for d in D.values() for k in d.values() if k})
    out.update({k: "wall" for k in E["walls"]})
    out.update({k: "region" for k in E["regions"]})
    return out
