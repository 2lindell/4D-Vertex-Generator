"""Oxitic's closed database on the 3-sphere, as the swirlprism one (sphere_map/atlas_db.py on claude/sharp-rubin-c0puiw):
from the pieces by their signs (f4_signmap) and their gluing over the whole 3-sphere (f4_sphere).

The domain. Every region volume of C u r4 C has a twin under its own chamber's swap (C's; r4 swap r4 in r4 C) and none
is its own twin, so one of each pair makes a fundamental domain of oxitic with r1 r4 (which normalises it): every region
volume of the 3-sphere is a copy of exactly one of them, whole. The twins are chosen to keep the domain connected
(across walls, from the largest volume of C). Its boundary is walls and mirrors only.

Its records:
  * volumes: the chosen region volumes, each with its region and the faces round it;
  * faces: a piece of one wall between two region volumes (its wall faces joined across arcs), with its two regions
    and its outline, the arcs used by one of its wall faces only, each named by the line it lies on (or the walls
    meeting there);
  * closure: every face has a region on both sides (a mirror's other side from the gluing); every outline closes;
    every line piece on an outline ends on a point or on another curve; every volume's faces close round it.

    python f4_atlasdb.py oxitic        (after f4_signmap.py and f4_sphere.py)

Writes exact/f4_atlasdb_<group>.json (records and checks) and .pkl.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "a4_atlas"))   # (the exact-map steps' code)
from datapath import DP  # noqa: E402

BND = {0, 1, 2, 3, 4}


def main(group):
    X = pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb"))
    faces, segs = X["faces"], X["segments"]
    SS = pickle.load(open(DP(f"a4_seedsolve_{group}.pkl"), "rb"))
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    SPH = pickle.load(open(DP(f"a4_sphere_{group}.pkl"), "rb"))
    names, wall = SM["names"], SM["wall"]
    nm = lambda k: names.get(k, k)  # noqa: E731
    side_piece, region, vol = SM["side_piece"], SM["region"], SM["volume"]
    seg_key, pt_key = SS["seg_key"], SS["pt_key"]
    twin = {v: w for v, (g, w) in SPH["vol_swap"].items()}
    across = SPH["across"]
    report = defaultdict(list)
    # (one curve traced twice (two arcs with the same ends and surfaces, about 1e-5 apart) splits the faces round it
    #  between the copies: arcs are counted by their curve, the copies joined)
    import numpy as np
    import a4_walls as W
    canon = list(range(len(segs)))
    by_ends = defaultdict(list)
    for i, sg in enumerate(segs):
        by_ends[(frozenset(sg["ends"]), frozenset(sg["on"]))].append(i)
    dup = 0
    for grp in by_ends.values():
        for a in range(len(grp)):
            for b in range(a):
                i, j = grp[a], grp[b]
                if canon[j] != j:
                    continue
                Q = np.asarray(segs[i]["pts"], float)
                if max(W.seg_dist(q, segs[j]["pts"]) for q in Q[::max(1, len(Q) // 8)]) < 1e-4:
                    canon[i] = j
                    dup += 1
                    break
    report["arcs that are a second copy of a curve (joined)"] = dup
    cyc = lambda fi: [canon[i] for i, _ in faces[fi]["cycle"]]  # noqa: E731
    vreg = {}
    vsize = Counter(vol)
    for p, v in enumerate(vol):
        vreg.setdefault(v, region[p])
    vch = {v: SM["pieces"][min(p for p in range(len(vol)) if vol[p] == v)][0] for v in vreg}

    # ---------------------------------------------------------------- the domain: one volume of each twin pair
    adj = defaultdict(Counter)
    for fi in wall:
        a, b = side_piece.get((fi, 0)), side_piece.get((fi, 1))
        if a is not None and b is not None and vol[a] != vol[b]:
            adj[vol[a]][vol[b]] += 1
            adj[vol[b]][vol[a]] += 1
    chosen = set()
    start = max((v for v in vreg if vch[v] == "C"), key=lambda v: vsize[v])
    frontier = [start]
    while len(chosen) * 2 < len(vreg):
        best = None
        for v in sorted(chosen) or frontier:
            for w, n in adj[v].items():
                if w not in chosen and twin.get(w) not in chosen and (best is None or n > best[0]):
                    best = (n, w)
        if not chosen:
            best = (0, start)
        if best is None:                        # (not reachable across walls: any one left)
            w = next(v for v in sorted(vreg) if v not in chosen and twin.get(v) not in chosen)
            report["volumes chosen apart from the rest (not reached across walls)"].append(nm(vreg[w]))
            best = (0, w)
        chosen.add(best[1])
    comp_n = 0
    seen = set()
    for v in chosen:
        if v in seen:
            continue
        comp_n += 1
        todo = [v]
        seen.add(v)
        while todo:
            u = todo.pop()
            for w in adj[u]:
                if w in chosen and w not in seen:
                    seen.add(w)
                    todo.append(w)
    report["volumes in the domain"] = len(chosen)
    report["the domain's connected parts (across walls)"] = comp_n
    report["regions in the domain"] = Counter(nm(vreg[v]) for v in chosen)
    report["regions missing from the domain"] = sorted({nm(r) for r in region.values()} -
                                                       {nm(vreg[v]) for v in chosen})

    # ---------------------------------------------------------------- faces: one wall between two volumes
    def vside(fi, sd):
        p = side_piece.get((fi, sd))
        return None if p is None else vol[p]
    key_of = {}
    for fi in wall:
        va, vb = vside(fi, 0), vside(fi, 1)
        if not ({va, vb} & chosen):
            continue
        key_of[fi] = (wall[fi], va, vb if vb is not None else ("beyond", faces[fi]["surface"]))
    by_arc = defaultdict(list)
    for fi in key_of:
        for i in cyc(fi):
            by_arc[i].append(fi)
    par = {fi: fi for fi in key_of}

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i, fs in by_arc.items():
        for a in fs:
            for b in fs:
                if a < b and key_of[a] == key_of[b] and faces[a]["surface"] == faces[b]["surface"]:
                    par[root(a)] = root(b)
    comps = defaultdict(list)
    for fi in key_of:
        comps[root(fi)].append(fi)
    point_names = {v: nm(k) for v, k in pt_key.items()}
    recs = []
    for fs in comps.values():
        k, va, vb = key_of[fs[0]]
        cnt = Counter(i for fi in fs for i in cyc(fi))
        outline = [i for i, c in cnt.items() if c % 2]
        deg = Counter(v for i in outline for v in segs[i]["ends"])
        closed = all(c % 2 == 0 for c in deg.values())
        ra = vreg[va] if va is not None else None
        rb = vreg[vb] if isinstance(vb, int) else across.get(fs[0])
        lines = Counter(nm(seg_key[i]) if i in seg_key else "" for i in outline)
        recs.append({"wall": nm(k), "faces": sorted(fs), "surface": faces[fs[0]]["surface"],
                     "volumes": [va, vb if isinstance(vb, int) else None],
                     "regions": [nm(ra) if ra else None, nm(rb) if rb else None],
                     "outline": outline, "outline_closed": closed,
                     "outline_lines": {k_ or "(walls meeting)": n for k_, n in lines.items()},
                     "corners": sorted({point_names[v] for i in outline for v in segs[i]["ends"] if v in point_names})})
    report["faces (a wall between two region volumes)"] = len(recs)
    report["faces by wall"] = dict(sorted(Counter(r["wall"] for r in recs).items()))

    # ---------------------------------------------------------------- closure
    report["closure: faces with a side of no region"] = [
        (r["wall"], r["regions"]) for r in recs if None in r["regions"]][:30]
    report["closure: faces whose outline does not close"] = [(r["wall"], r["regions"]) for r in recs
                                                             if not r["outline_closed"]][:30]
    # (a line piece on an outline ends on a named point, or where another curve of the outline meets it)
    ends = Counter()
    bad_end = []
    for r in recs:
        for i in r["outline"]:
            if i in seg_key:
                for v in segs[i]["ends"]:
                    ends[(seg_key[i], v)] += 1
    line_deg = Counter()
    for i, k in seg_key.items():
        for v in segs[i]["ends"]:
            line_deg[(k, v)] += 1
    # (other curves of the map at a point: an outline's arc off this line, another line's, or the chamber's edge)
    curves_at = defaultdict(set)
    for r in recs:
        for i in r["outline"]:
            for v in segs[i]["ends"]:
                curves_at[v].add(seg_key.get(i, ("meet", i)))
    for i, sg in enumerate(segs):
        if i in seg_key or sum(m in BND for m in sg["on"]) >= 2:
            for v in sg["ends"]:
                curves_at[v].add(seg_key.get(i, "edge"))
    arcs_at = defaultdict(list)
    for i, sg in enumerate(segs):
        for v in sg["ends"]:
            arcs_at[v].append(i)
    for (k, v), n in line_deg.items():
        on_bnd = any(m in BND for sg in (segs[i] for i in arcs_at[v]) for m in sg["on"])
        if n == 1 and v not in pt_key and not (curves_at[v] - {k}) and not on_bnd:
            # (a line ending on the domain's boundary goes on into the copy across it: no loose end)
            bad_end.append((nm(k), int(v)))
    report["closure: line ends on no point and no other curve"] = bad_end[:30]
    report["closure: line ends on no point and no other curve (count)"] = len(bad_end)
    # (every chosen volume: its faces close round it, with the mirror faces it touches)
    vol_faces = defaultdict(list)
    for fi in live_faces(faces, side_piece):
        for sd in (0, 1):
            p = side_piece.get((fi, sd))
            if p is not None and vol[p] in chosen:
                other_p = side_piece.get((fi, 1 - sd))
                if fi in wall or other_p is None:
                    vol_faces[vol[p]].append(fi)
    open_vols = []
    for v in chosen:
        cnt = Counter(i for fi in vol_faces[v] for i in cyc(fi))
        odd = sum(1 for c in cnt.values() if c % 2)
        if odd:
            open_vols.append((nm(vreg[v]), odd))
    report["closure: volumes whose faces do not close round them (arcs used an odd number of times)"] = open_vols
    vrec = [{"volume": v, "region": nm(vreg[v]), "chamber": vch[v], "pieces": vsize[v],
             "faces": [n for n, r in enumerate(recs) if v in r["volumes"]]} for v in sorted(chosen)]
    out = {"volumes": vrec, "faces": recs, "chosen": sorted(chosen), "twin": twin}
    pickle.dump(out, open(DP(f"a4_atlasdb_{group}.pkl"), "wb"))
    json.dump({"report": report, "volumes": vrec, "faces": recs}, open(DP(f"a4_atlasdb_{group}.json"), "w"),
              indent=1, default=str)
    print(json.dumps(report, indent=1, default=str)[:6000])


def live_faces(faces, side_piece):
    return sorted({fi for fi, _ in side_piece})


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
