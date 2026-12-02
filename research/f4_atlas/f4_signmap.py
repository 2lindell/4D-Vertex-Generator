"""The map's pieces by their signs (the swirlprism 3-sphere map's way, sphere_map/build.py on claude/sharp-rubin-c0puiw).

A piece of the arrangement is the set of points with one sign on every surface of its chamber; so each side of a face is
a piece, named exactly by the signs of the surfaces at the face's deepest point (its own surface's sign the side's: side 0
is where its normal points, + ). No order round the arcs and no point off a face is used.

A piece's region is read on the faces round it that are no wall (one reading each, exact/f4_facereads_<group>.pkl: a face that
is no wall has one region on both its sides). Pieces join into region volumes across faces that are no wall, the plane
between the map's two chambers included. A wall face's two regions are its two pieces'.

    python f4_signmap.py oxitic        (after ../a4_atlas/a4_seedsolve.py with SEEDSOLVE_READ=1)

Writes exact/f4_signmap_<group>.pkl (pieces, the faces' side pieces, regions, volumes) and exact/f4_signmap_<group>.json (checks).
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "a4_atlas"))   # (the exact-map steps' code)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
from a4_facepoint import face_point  # noqa: E402

TOL = 1e-9          # (a surface this close to zero at a face's deepest point: the point is on it, reported)


def deepest(F):
    cand = [np.asarray(x, float) for x in list(F.get("inner pts", [])) + list(F["probes"])]
    if not cand:
        return None
    L = np.asarray(F["loop"], float)
    return max(cand, key=lambda c: float(np.min(np.linalg.norm(L - c, axis=1))))


def chamber(x):
    b1, b4 = x[1] - x[0], x[3] - x[2]       # (beta1, beta4: b = (beta2, beta1 + beta2, beta3, beta3 + beta4))
    return {(True, True): "C", (False, True): "R1", (True, False): "R4", (False, False): "Q"}[(b1 > 0, b4 > 0)]


def main(group):
    import exactspec
    SP = exactspec.get(group)
    B = exactspec.B
    X = pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb"))
    faces = X["faces"]
    SS = pickle.load(open(DP(f"a4_seedsolve_{group}.pkl"), "rb"))
    reads = pickle.load(open(DP(f"a4_facereads_{group}.pkl"), "rb"))
    kind_of, name_of, wall = SS["kinds"], SS["names"], dict(SS["wall"])
    # (a face reading a shape the atlas does not list, no region: a wall the atlas misses. Kept as a wall, named by its
    #  key and reported, so the regions it parts stay apart)
    unlisted = Counter(k for fi, k in reads.items() if k is not None and k not in kind_of)
    for fi, k in reads.items():
        if k is not None and k not in kind_of:
            wall[fi] = k
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contic_atlas"))
    from given_names import OXITIC as GIVEN
    name_of = {**name_of, **{k: GIVEN.get(k, f"unlisted wall {k}") for k in unlisted}}
    nS = len(SP.exprs)
    fns = [sp.lambdify([B], e, "numpy") for e in SP.exprs]
    BND = {0, 1, 2, 3}                      # (the map's boundary: T's faces (the cut b2 = b4 is no surface))
    active = {ch: [k for k in range(nS) if ch in SP.tags[k]] for ch in ("C", "R1", "R4", "Q")}
    report = defaultdict(list)
    report["walls the atlas's seeds do not reach (faces read as them)"] = {name_of[k]: n for k, n in unlisted.items()}

    # (the map's faces: as a4_seedsolve's live faces)
    # (the map's faces: the seed solve's own, read in this domain; a face read in an earlier domain is not one)
    live = sorted(fi for fi in SS.get("live", reads) if fi in reads and not faces[fi].get("outer"))
    pts, side_piece, piece_id, piece_rows = {}, {}, {}, []
    on_other = Counter()
    for fi in live:
        F = faces[fi]
        x = face_point(F, lambda y, k=F["surface"]: np.array([(fns[k](y + 1e-6 * e) - fns[k](y - 1e-6 * e)) / 2e-6
                                                             for e in np.eye(4)]))
        if x is None:
            continue
        k = F["surface"]
        v = np.array([float(f(x)) for f in fns])
        near = [m for m in range(nS) if m != k and abs(v[m]) < TOL]
        if near:
            on_other[len(near)] += 1
        pts[fi] = x
        for sd in (0, 1):
            s = np.sign(v)
            s[k] = 1 if sd == 0 else -1
            if k in BND and sd == 1:
                side_piece[(fi, sd)] = None                 # (outside the map)
                continue
            y = x.copy()                                    # (on beta1 = 0 or beta4 = 0: the side's own chamber)
            if k == 4:
                y[1] += 1e-9 if sd == 0 else -1e-9
            if k == 5:
                y[3] += 1e-9 if sd == 0 else -1e-9
            ch = chamber(y)
            if ch not in active:
                report["face sides in no chamber of the map"].append((int(fi), sd, ch))
                continue
            key = (ch, tuple(int(s[m]) for m in active[ch]))
            if key not in piece_id:
                piece_id[key] = len(piece_rows)
                piece_rows.append(key)
            side_piece[(fi, sd)] = piece_id[key]
    nP = len(piece_rows)
    report["faces whose deepest point lies on another surface too (count of surfaces: faces)"] = dict(on_other)

    # (each piece's region: the readings of the faces round it that are no wall)
    region_kind = {k for k, kd in kind_of.items() if kd == "region"}
    votes = defaultdict(Counter)
    for (fi, sd), p in side_piece.items():
        if p is None or fi in wall:
            continue
        r = reads.get(fi)
        if r in region_kind:
            votes[p][r] += 1
    region = {}
    for p in range(nP):
        if votes[p]:
            (r, n), *rest = votes[p].most_common()
            region[p] = r
            if rest:
                report["pieces whose faces read two regions"].append(
                    (p, {name_of.get(a, a): b for a, b in votes[p].items()}))
    report["pieces"] = nP
    report["pieces with no face that is no wall (region not read)"] = sum(1 for p in range(nP) if p not in region)

    # (region volumes: pieces joined across faces that are no wall)
    par = list(range(nP))

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for fi in live:
        if fi in wall:
            continue
        a, b = side_piece.get((fi, 0)), side_piece.get((fi, 1))
        if a is not None and b is not None:
            par[root(a)] = root(b)
    vol_regions = defaultdict(Counter)
    for p in range(nP):
        if p in region:
            vol_regions[root(p)][region[p]] += 1
    report["volumes (pieces joined across faces that are no wall)"] = len({root(p) for p in range(nP)})
    report["volumes whose pieces read two regions"] = [
        {name_of.get(a, a): b for a, b in c.items()} for c in vol_regions.values() if len(c) > 1][:30]
    vol_region = {v: c.most_common(1)[0][0] for v, c in vol_regions.items()}
    # (a piece with no reading takes its volume's region)
    for p in range(nP):
        if p not in region and root(p) in vol_region:
            region[p] = vol_region[root(p)]
    report["pieces whose region is still unknown"] = sum(1 for p in range(nP) if p not in region)

    # (each wall face's two regions: its two pieces')
    side_key = {}
    same, none_ = Counter(), 0
    for fi in live:
        a, b = side_piece.get((fi, 0)), side_piece.get((fi, 1))
        ra = region.get(a) if a is not None else None
        rb = region.get(b) if b is not None else None
        side_key[fi] = [ra, rb]
        if fi in wall:
            if (a is not None and ra is None) or (b is not None and rb is None):
                none_ += 1
            if ra is not None and ra == rb:
                same[(name_of.get(wall[fi]), name_of.get(ra), faces[fi]["surface"])] += 1
    report["wall faces with a side of unknown region"] = none_
    report["wall faces with the same region on both sides (wall, region, surface)"] = [
        (*k, n) for k, n in same.most_common()]
    # (against the sides from the neighbouring faces' readings, a4_seedsolve)
    diff = Counter()
    for fi in wall:
        old = SS["side_key"].get(fi)
        if old is None:
            continue
        for sd in (0, 1):
            if old[sd] is not None and side_key[fi][sd] is not None and old[sd] != side_key[fi][sd]:
                diff[(name_of.get(old[sd]), name_of.get(side_key[fi][sd]))] += 1
    report["wall face sides that differ from the neighbour reading (was, now)"] = [(*k, n) for k, n in diff.most_common(30)]

    # (each wall's region pairs, and each region's walls)
    pairs = defaultdict(Counter)
    for fi, key in wall.items():
        a, b = side_key[fi]
        pairs[name_of.get(key)][tuple(sorted(map(str, (name_of.get(a), name_of.get(b)))))] += 1
    report["region pairs of each wall (faces)"] = {w: {" | ".join(k): n for k, n in c.most_common()}
                                                   for w, c in sorted(pairs.items())}
    placed = {name_of.get(r) for r in region.values()}
    want = {name_of[k] for k, kd in kind_of.items() if kd == "region"}
    report["regions against the atlas"] = {"atlas": len(want), "placed": len(placed & want),
                                           "missing": sorted(want - placed)}
    pickle.dump({"pieces": piece_rows, "side_piece": side_piece, "region": region, "volume": [root(p) for p in range(nP)],
                 "side_key": side_key, "points": pts, "wall": wall, "names": name_of},
                open(DP(f"a4_signmap_{group}.pkl"), "wb"))
    json.dump(report, open(DP(f"a4_signmap_{group}.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != "region pairs of each wall (faces)"}, indent=1,
                     default=str)[:5000])


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
