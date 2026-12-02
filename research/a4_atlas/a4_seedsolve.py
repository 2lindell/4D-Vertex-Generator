"""The map's shapes from their seeds alone, on the exact curve graph (a4_seedsolve_<group>.pkl / .json).

No point of the map is read to name it. The atlas's seeds (exactspec's shapes: each read once, at the seed, to name its
shape's key) are placed on the exact map, and every shape is grown from them over the exact curves:

  * walls: a wall is the face of its surface holding its seed (and its swap image), and every face it joins across a
    curve where it hits no other wall; all walls grown together until nothing changes. An edge of a wall is a curve
    where it hits another wall.
  * regions: the cells of the arrangement come from the order of the faces round every arc (read from exact points
    of each face a little way off the arc, in the plane across it); a region is the cell holding its seed and every
    cell it joins across a face that is no wall.
  * lines: the arc holding the line's seed, and the arcs it runs on into along its own curve through points where no
    other wall comes in.
  * points: the map point at the seed.

What no seed reaches, and what two seeds claim, is reported, not guessed.

    python a4_seedsolve.py kicontic
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
import a4_exact as E  # noqa: E402
import a4_pieces as P  # noqa: E402
import a4_walls as W  # noqa: E402

BZ = P.BZ
REL = W.REL


class _Plane:
    """(x - c) . a = 0, as a surface for Newton's method."""

    def __init__(self, c, a):
        self.c, self.a = np.asarray(c, float), np.asarray(a, float)

    def f(self, x):
        return float((x - self.c) @ self.a)

    def g(self, x):
        return self.a


class _Ball:
    def __init__(self, c, r):
        self.c, self.r = np.asarray(c, float), r

    def f(self, x):
        return float((x - self.c) @ (x - self.c) - self.r ** 2)

    def g(self, x):
        return 2 * (x - self.c)


def to3(v):
    return np.asarray(v, float) @ BZ.T


def surface_swap(SP):
    """The swap on the surfaces, exactly (a4_walls.swap_of_surfaces)."""
    W.SPEC = SP
    sw = W.swap_of_surfaces(len(SP.exprs))
    return [sw.get(k) for k in range(len(SP.exprs))]


def shape_seeds(group, SP, surfs):
    """Every atlas seed (and its swap image): (name, kind, key, point, the surfaces it lies on). Wall, line and point
    seeds are put exactly on their sets first (W.dims_of_f4's rule); each seed is read once there for its key."""
    codim = {"wall": 1, "line": 2, "point": 3}
    import exactspec
    exactspec.CENTRAL = True
    rows, pts, sets = [], [], []
    for nm_, kind, x in W.exactspec_shapes(group):
        x = np.asarray(x, float)
        x = x / x.sum()
        if kind in codim:
            on = [k for k in range(4) if abs(x[k]) < 1e-12]
            rest = sorted((REL(S, x), k) for k, S in enumerate(surfs) if k >= 4)
            on += [k for r, k in rest if r < 1e-3][:max(0, codim[kind] - len(on))]
            y, ok = E.newton(x, [surfs[k] for k in on]) if on else (x, True)
            if not (ok and np.linalg.norm(y - x) < 1e-3 and y.min() > -1e-12):
                print(f"  seed of {nm_} ({kind}) not put on its set; left out", flush=True)
                continue
            x = np.clip(y, 0, None)
            sets.append(on)
        else:
            sets.append([])
        rows.append((nm_, kind))
        pts.append(x)
    # (the mirrors carry contic's own walls, as in a4_walls)
    if group in ("kicontic", "iocontic"):
        cm = json.load(open(os.path.join(os.path.dirname(HERE), "f4_atlas", "f4_map_contic.json")))
        for t in cm["types"]:
            if t["dim"] == "wall" and t.get("mirrors"):
                x = np.array([float(v) for v in t["beta"].strip("()").split(",")])
                rows.append((t["id"], "wall"))
                pts.append(x / x.sum())
                sets.append([])
    keys = SP.classify(pts)
    SW = surface_swap(SP) if SP.perm is not None else None
    out = []
    for (nm_, kind), x, k, st in zip(rows, pts, keys, sets):
        if k is None:
            print(f"  seed of {nm_} reads no shape; left out", flush=True)
            continue
        # (oxitic: the images come with the seeds, each in its own chamber of the map's tetrahedron C u r4 C)
        for y in ([x, SP.swap(x)] if SP.perm is not None and group != "oxitic" else [x]):
            y = np.asarray(y, float)
            on = [m for m in range(len(surfs)) if (m < 4 and abs(y[m]) < 1e-12) or (m >= 4 and REL(surfs[m], y) < 1e-9)]
            # (the surfaces defining the shape: those the seed was put on, carried by the swap with it)
            dset = st if y is x else ([SW[m] for m in st] if SW else [])
            out.append({"name": nm_, "kind": kind, "key": k, "x": y, "on": on, "set": [m for m in dset if m is not None]})
    return out


def main(group):
    import exactspec
    SP = exactspec.get(group)
    surfs = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    X = pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb"))
    segs, faces, Pts = X["segments"], X["faces"], X["points"]
    nS = len(surfs)
    report = defaultdict(list)

    # (oxitic's map is the tetrahedron C u r4 C (sheet ox in C, sheet oxb in r4 C, across the mirror beta4 = 0), cut
    #  from the arrangement made over four chambers: a face is the map's where it lies in C or r4 C and its surface is
    #  one of that chamber's (exactspec's tags: elsewhere the surface is met by no curve of the chamber's other
    #  surfaces, so its faces there cut nothing). The plane beta1 = 0 (surface 4) bounds the map, as the mirrors do)
    def chamber_of(fi):
        F = faces[fi]
        cand = [np.asarray(x, float) for x in list(F.get("inner pts", [])) + list(F["probes"])] or [np.asarray(F["loop"][0])]
        L = np.asarray(F["loop"], float)
        x = max(cand, key=lambda c: float(np.min(np.linalg.norm(L - c, axis=1))))
        b1, b4 = x[1] - x[0], x[3] - x[2]          # (beta1, beta4: b = (beta2, beta1 + beta2, beta3, beta3 + beta4))
        return {(True, True): "C", (False, True): "R1", (True, False): "R4", (False, False): "Q"}[(b1 > 0, b4 > 0)]
    BND = set(range(4))
    if group == "oxitic":
        # (oxitic's domain: the tetrahedron A = T n {b2 >= b4}, the half of T the swap (b1 <-> b3, b2 <-> b4) does not
        #  carry onto itself: corners e1, e2, e3 and (e2 + e4) / 2. Its faces lie on b1 = 0, b3 = 0, b4 = 0 and the cut
        #  b2 = b4 (no surface: faces crossing it are clipped where drawn); beta1 = 0 and beta4 = 0 run inside it. A
        #  face is the map's where its surface is one of its chamber's and some of it lies in A)
        live = set()
        for fi, F in enumerate(faces):
            k = F["surface"]
            if F.get("outer"):
                continue                # (a loop round a cluster of curves, no face: a4_outerloops)
            L = np.asarray(F["loop"], float)
            if (L[:, 1] - L[:, 3]).max() < 1e-9:
                continue
            ch = chamber_of(fi)
            if k in (4, 5) or ch in SP.tags[k]:
                live.add(fi)
    elif SP.tags is not None:
        live = {fi for fi, F in enumerate(faces) if chamber_of(fi) in SP.tags[F["surface"]]}
    else:
        live = set(range(len(faces)))
    live_faces = sorted(live)            # (kept: "live" is used again below for the map's points)
    allowed = defaultdict(bool, {fi: True for fi in live})
    report["faces of the map"] = f"{len(live)} of the arrangement's {len(faces)}"

    # ---------------------------------------------------------------- the faces beside every arc, on each surface
    beside = defaultdict(list)            # (surface, segment) -> [(face, forward)]
    for fi, F in enumerate(faces):
        if fi not in live:
            continue
        for i, fw in F["cycle"]:
            beside[(F["surface"], i)].append((fi, fw))
    at_point = defaultdict(set)           # point -> faces with it on their loop
    for fi, F in enumerate(faces):
        if fi not in live:
            continue
        for i, _ in F["cycle"]:
            for v in segs[i]["ends"]:
                at_point[v].add(fi)

    seeds = shape_seeds(group, SP, surfs)
    print(f"  {len(seeds)} seeds placed (swap images included)", flush=True)
    name_of = {s["key"]: s["name"] for s in seeds}
    kind_of = {s["key"]: s["kind"] for s in seeds}

    # ---------------------------------------------------------------- walls
    wall_seed_faces = defaultdict(set)    # key -> faces
    for s in seeds:
        if s["kind"] != "wall":
            continue
        got = []
        on = [m for m in s["on"] if m < 4] or s["on"]       # (a wall seed on a mirror: the mirror's wall)
        for m in on:
            fi = W.face_of(X, surfs, m, s["x"])
            if fi is not None and fi in live:
                got.append(fi)
        if not got:
            report["wall seeds in no face"].append((s["name"], [int(m) for m in s["on"]]))
        if len(got) > 1:
            report["wall seeds on more than one surface (on a curve): all its faces taken"].append(
                (s["name"], [int(faces[f]["surface"]) for f in got]))
        wall_seed_faces[s["key"]] |= set(got)

    # ---------------------------------------------------------------- cells: the faces' order round every arc
    par = {}

    def root(a):
        par.setdefault(a, a)
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            par[max(a, b, key=str)] = min(a, b, key=str)
    OUT = ("outside",)
    for fi, F in enumerate(faces):
        root((fi, 0))
        root((fi, 1))
        if F["surface"] in BND and fi in live:
            join((fi, 1), OUT)                # (a mirror's normal points into the chamber: side 1 is outside)
    bad_order, pending = [], []
    for i, s in enumerate(segs):
        ent = [(m, fi, fw) for m in s["on"] for fi, fw in beside.get((m, i), ())]
        if len(ent) < 2:
            continue
        Q = np.asarray(s["pts"], float)
        if len(Q) < 3:
            continue
        j = len(Q) // 2
        x = Q[j]
        t = Q[j + 1] - Q[j - 1]
        t = t - t.mean()
        t /= np.linalg.norm(t)
        ends = [np.asarray(Pts[v], float) for v in s["ends"]]
        r = min(1e-3, 0.3 * min(np.linalg.norm(x - e) for e in ends))
        t3 = to3(t)
        t3 /= np.linalg.norm(t3)
        e1 = np.cross(t3, [1.0, 0, 0])
        if np.linalg.norm(e1) < 0.3:
            e1 = np.cross(t3, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t3, e1)

        def angles(rr):
            out = []
            for m, fi, fw in ent:
                n = P.normal(surfs[m], x)
                if np.linalg.norm(n) < 1e-12:
                    return None
                n3 = to3(n)
                d3 = np.cross(n3, t3 if fw else -t3)          # (the face lies left of its walk, seen down the normal)
                d = d3 @ BZ
                d /= np.linalg.norm(d) + 1e-300
                p, ok = E.newton(x + rr * d, [surfs[m], _Plane(x, t), _Ball(x, rr)])
                if not ok or np.linalg.norm(p - x - rr * d) > rr * 0.7:
                    p = x + rr * d
                q3 = to3(p - x)
                out.append((float(np.arctan2(q3 @ e2, q3 @ e1)), m, fi, n3))
            return sorted(out, key=lambda a: a[0])
        A1 = angles(r)
        if A1 is None:
            report["arcs where a surface is singular (cells not joined there)"].append(i)
            continue
        A2 = angles(r / 4)
        if A2 is not None and [a[2] for a in A1] != [a[2] for a in A2]:
            # (the order the same a quarter of the way in: else the faces leave too close together to order there)
            bad_order.append(i)
        n_ = len(A1)
        for a in range(n_):
            ang_a, ma, fa, na = A1[a]
            ang_b, mb, fb, nb = A1[(a + 1) % n_]
            # (the cell turning from face a to face b, anticlockwise round the arc: on a's side towards b, on b's
            #  side towards a)
            da = np.cross(t3, np.array([np.cos(ang_a), np.sin(ang_a), 0]) @ np.array([e1, e2, t3]))
            db = -np.cross(t3, np.array([np.cos(ang_b), np.sin(ang_b), 0]) @ np.array([e1, e2, t3]))
            sa = 0 if na @ da > 0 else 1
            sb = 0 if nb @ db > 0 else 1
            # (how clearly the two faces stand apart round the arc: the angle between them, much less trusted where
            #  the faces' order changes nearer the arc)
            gap = (ang_b - ang_a) % (2 * np.pi) if n_ > 1 else 0.0
            pending.append((gap * (0.01 if i in bad_order else 1.0), (fa, sa), (fb, sb)))
    # (the joins applied from the clearest down; one that would put both sides of a face in one cell is refused: a
    #  face always parts two cells, so such a join comes from a wrong order round some arc)
    members = defaultdict(dict)
    for fi in range(len(faces)):
        for sd in (0, 1):
            members[root((fi, sd))].setdefault(fi, set()).add(sd)
    refused = 0
    for _, a_, b_ in sorted(pending, key=lambda z: -z[0]):
        ra, rb = root(a_), root(b_)
        if ra == rb:
            continue
        small, big = (ra, rb) if len(members[ra]) < len(members[rb]) else (rb, ra)
        mb = members[big]
        if any(f in mb and (mb[f] | sd_) == {0, 1} for f, sd_ in members[small].items()):
            refused += 1
            continue
        join(ra, rb)
        r = root(ra)
        keep, other = (big, small) if r == big else (small, big)
        for f, sd_ in members[other].items():
            members[keep].setdefault(f, set()).update(sd_)
        members.pop(other, None)
    report["joins of cells refused (they would put both sides of a face in one cell)"] = refused
    report["arcs whose faces' order changes nearer the arc"] = bad_order[:60]
    report["arcs whose faces' order changes nearer the arc (count)"] = len(bad_order)
    cells = defaultdict(list)
    for fi in sorted(live):
        for sd in (0, 1):
            cells[root((fi, sd))].append((fi, sd))
    print(f"  {len(cells)} cells (the outside one included)", flush=True)

    def cell_of(y):
        """The cell holding the point y: along rays from y, the first surface crossed, the face of it crossed and its
        side towards y; three rays must agree."""
        got = []
        rng = np.random.default_rng(7)
        # (a surface through y itself, as where a region's central seed lies on a surface crossing it: not a wall
        #  there, since the seed is the region's; the rays go on to the first other surface)
        through = {k for k in range(nS) if REL(surfs[k], y) < 1e-12}
        for _ in range(12):
            d = rng.normal(size=4)
            d -= d.mean()
            d /= np.linalg.norm(d)
            # (up to the chamber's faces)
            tmax = min([-y[k] / d[k] for k in range(4) if d[k] < -1e-12] + [1.0])
            ts = np.linspace(0, tmax, 4001)[1:]
            hits = []
            for k in range(nS):
                if k in through:
                    continue
                fv = np.array([surfs[k].f(y + tt * d) for tt in ts])
                f0 = surfs[k].f(y)
                sg = np.sign(np.concatenate([[f0], fv]))
                for j in np.nonzero(sg[1:] * sg[:-1] <= 0)[0][:6]:
                    lo, hi = (0.0 if j == 0 else ts[j - 1]), ts[j]
                    flo = f0 if j == 0 else fv[j - 1]
                    for _ in range(80):
                        mid = (lo + hi) / 2
                        fm = surfs[k].f(y + mid * d)
                        if np.sign(fm) == np.sign(flo):
                            lo, flo = mid, fm
                        else:
                            hi = mid
                    hits.append((hi, k))
            # (the first crossing of a face of the map: a surface's faces outside its own chambers are none)
            fi = None
            for tt, k in sorted(hits):
                if tt < 1e-9:
                    continue
                h = y + tt * d
                f_ = W.face_of(X, surfs, k, h)
                if f_ is not None and f_ in live:
                    fi = f_
                    break
            if fi is None:
                continue
            n = P.normal(surfs[k], h)
            sd = 0 if n @ (y - h) > 0 else 1
            got.append(root((fi, sd)))
            if len(got) == 3:
                break
        if not got:
            return None, "no ray found a face"
        if len(set(got)) > 1:
            return max(set(got), key=got.count), f"rays disagree: {len(set(got))} cells"
        return got[0], ""


    seed_cell = []                         # (region key, name, its cell)
    for s in seeds:
        if s["kind"] != "region":
            continue
        c, why = cell_of(s["x"])
        if why:
            report["region seeds placed with a doubt"].append((s["name"], why))
        if c is None:
            continue
        if c == root(OUT):
            report["region seeds in the outside cell"].append(s["name"])
            continue
        seed_cell.append((s["key"], s["name"], c))

    def hit(wall, k, i):
        return any(m != k and any(fj in wall for fj, _ in beside.get((m, i), ())) for m in segs[i]["on"])

    def flood(wall, start, key_of_start=None):
        """The faces reached from start across arcs where no wall of `wall` is hit (on start's surface)."""
        mine, todo = set(start), list(start)
        while todo:
            fi = todo.pop()
            k = faces[fi]["surface"]
            for i, _ in faces[fi]["cycle"]:
                if hit(wall, k, i):
                    continue
                for fj, _ in beside[(k, i)]:
                    if fj not in mine and fj not in wall and allowed[fj]:
                        mine.add(fj)
                        todo.append(fj)
        return mine

    if os.environ.get("SEEDSOLVE_CELLS_ONLY"):
        # (the cells and the seeds' cells, for looking into a leak between regions)
        pickle.dump({"cells": {(fi, sd): root((fi, sd)) for fi in range(len(faces)) for sd in (0, 1)},
                     "seed_cells": seed_cell, "wall_seed_faces": dict(wall_seed_faces), "out": root(OUT),
                     "beside": dict(beside), "allowed": dict(allowed) if SP.tags is not None else None},
                    open(DP(f"a4_seedsolve_cells_{group}.pkl"), "wb"))
        print("  cells saved", flush=True)
        return

    def grow(starts):
        """Every wall from its starting faces (seeds, and pieces accepted across crossings), across arcs where it hits
        no other wall, the walls of the last round; until nothing changes."""
        wall, seen_ = {f: k for k, fs in starts.items() for f in fs}, []
        clash = []
        for _ in range(30):
            new, clash = {}, []
            for key, st in sorted(starts.items()):
                for fi in flood({f: k for f, k in wall.items() if k != key}, st):
                    if fi in new and new[fi] != key:
                        clash.append((fi, new[fi], key))
                    else:
                        new[fi] = key
            if new == wall:
                break
            st_ = frozenset(new.items())
            if st_ in seen_:
                report["walls: no settled state (the rounds repeat)"].append(len(seen_))
                break
            seen_.append(st_)
            wall = new
        return wall, clash

    def regions(wall):
        reg = {}

        def rroot(a):
            reg.setdefault(a, a)
            while reg[a] != a:
                reg[a] = reg[reg[a]]
                a = reg[a]
            return a
        for c in cells:
            rroot(c)
        for fi, F in enumerate(faces):
            if F["surface"] not in BND and fi in live and fi not in wall:
                a, b = rroot(root((fi, 0))), rroot(root((fi, 1)))
                if a != b:
                    reg[max(a, b, key=str)] = min(a, b, key=str)
        region_of, joined = {}, []
        for key, nm_, c in seed_cell:
            r = rroot(c)
            if r in region_of and region_of[r] != key:
                joined.append((nm_, name_of.get(region_of[r])))
                continue
            region_of[r] = key
        side = {fi: [region_of.get(rroot(root((fi, sd)))) for sd in (0, 1)] for fi in range(len(faces))}
        comps = {rroot(c) for c in cells} - {rroot(root(OUT))}
        return side, joined, [c for c in comps if c not in region_of]

    def hit_free_pieces(wall):
        """Each wall's pieces joined across arcs where no other wall is: (key, faces)."""
        out = []
        for key in set(wall.values()):
            left = {f for f, k_ in wall.items() if k_ == key}
            while left:
                f0 = left.pop()
                comp, todo = {f0}, [f0]
                while todo:
                    fi = todo.pop()
                    k = faces[fi]["surface"]
                    for i, _ in faces[fi]["cycle"]:
                        if any(m != k and any(fj in wall for fj, _ in beside.get((m, i), ())) for m in segs[i]["on"]):
                            continue
                        for fj, _ in beside[(k, i)]:
                            if fj in left:
                                left.discard(fj)
                                comp.add(fj)
                                todo.append(fj)
                out.append((key, comp))
        return out

    # (walls grown from their seeds; then the pieces a wall would make across each wall it stops at tried
    #  one at a time: a piece is kept where it parts a region's cells into two holding different region seeds, else
    #  not; then all grown again from the seeds and the kept pieces, until no more is kept)
    # (SEEDSOLVE_READ=1: each face of the map read once, at its deepest point (of its points on the surface, the one
    #  farthest from its own loop): a wall where it reads a wall shape. The readings kept in a4_facereads_<group>.pkl,
    #  so a run stopped part way goes on from there)
    READ = os.environ.get("SEEDSOLVE_READ") == "1"
    if READ:
        rp = DP(f"a4_facereads_{group}.pkl")
        reads = pickle.load(open(rp, "rb")) if os.path.exists(rp) else {}
        # (the reading point: the deepest of the face's sample points that lie inside it, a4_facepoint; a face read
        #  before at a point off it is read again)
        from a4_facepoint import face_point
        pp = os.path.join(os.path.dirname(rp), os.path.basename(rp).replace("facereads", "facepoints"))
        rpts = pickle.load(open(pp, "rb")) if os.path.exists(pp) else {}
        todo = []
        for fi in sorted(live):
            F = faces[fi]
            x = face_point(F, surfs[F["surface"]].g)
            if x is None:
                continue
            if fi in reads and (fi in rpts and np.allclose(rpts[fi], x) or fi not in rpts and np.allclose(x, max(
                    [np.asarray(c, float) for c in list(F.get("inner pts", [])) + list(F["probes"])],
                    key=lambda c: float(np.min(np.linalg.norm(np.asarray(F["loop"], float) - c, axis=1)))))):
                rpts[fi] = x
                continue
            todo.append((fi, x))
            rpts[fi] = x
        report["faces read (again) at a point inside them"] = len(todo)
        print(f"  reading {len(todo)} faces ({len(reads)} read before)", flush=True)
        for n0 in range(0, len(todo), 2000):
            part = todo[n0:n0 + 2000]
            for (fi, _), k in zip(part, SP.classify([x for _, x in part], tol=1e-9)):
                reads[fi] = k
            pickle.dump(reads, open(rp, "wb"))
            pickle.dump(rpts, open(pp, "wb"))
            print(f"  {min(n0 + 2000, len(todo))} of {len(todo)} read", flush=True)
        wall = {fi: k for fi, k in reads.items() if fi in live and kind_of.get(k) == "wall"}
        clash = []
        side_key, joined, unseeded = regions(wall)
        # (each side of a wall face: the region read on the faces next to it round its arcs. A face that is no wall
        #  has one region on both its sides, so the face next to a wall face round an arc, on the side it turns to,
        #  gives that side's region; where the next face is a wall too, the side takes the region of that wall's
        #  side facing it (the same sector), carried on until every side reachable so is filled)
        reg_read = {fi: k for fi, k in reads.items() if fi in live and kind_of.get(k) == "region"}
        votes = defaultdict(lambda: defaultdict(float))
        nbr = defaultdict(list)
        for gap, a_, b_ in pending:
            for p_, q_ in ((a_, b_), (b_, a_)):
                if p_[0] not in wall:
                    continue
                if q_[0] in reg_read:
                    votes[p_][reg_read[q_[0]]] += gap
                elif q_[0] in wall:
                    nbr[p_].append((q_, gap))
        got_side = {p_: max(v.items(), key=lambda z: z[1])[0] for p_, v in votes.items()}
        report["wall face sides read from a neighbour"] = len(got_side)
        report["wall face sides whose neighbours read two regions"] = sum(
            1 for v in votes.values() if len(v) > 1 and sorted(v.values())[-2] > 0.25 * max(v.values()))
        for _ in range(200):
            new_ = {}
            for p_, nn in nbr.items():
                if p_ in got_side:
                    continue
                v = defaultdict(float)
                for q_, gap in nn:
                    if q_ in got_side:
                        v[got_side[q_]] += gap + 1e-9
                if v:
                    new_[p_] = max(v.items(), key=lambda z: z[1])[0]
            if not new_:
                break
            got_side.update(new_)
        side_key = {}
        for fi in live:
            if fi in wall:
                side_key[fi] = [got_side.get((fi, sd)) for sd in (0, 1)]
            elif fi in reg_read:
                side_key[fi] = [reg_read[fi], reg_read[fi]]
            if faces[fi]["surface"] in BND and fi in side_key:
                side_key[fi][1] = None                       # (a mirror's side 1 is outside)
        report["wall face sides with no region (no neighbour read)"] = sum(
            1 for fi in wall for sd in (0, 1) if side_key[fi][sd] is None and not (faces[fi]["surface"] in BND and sd == 1))
        joined, unseeded = [], []
        from collections import Counter as _C
        report["faces read as a shape the atlas does not list"] = _C(k for fi, k in reads.items()
                                                                       if fi in live and k not in kind_of).most_common(20)
        report["faces read as a line or point shape"] = _C(name_of.get(k) for fi, k in reads.items()
                                                           if fi in live and kind_of.get(k) in ("line", "point")).most_common()
        report["faces read as each region"] = _C(name_of.get(k) for fi, k in reads.items()
                                                 if fi in live and kind_of.get(k) == "region").most_common()
        print(f"  read: {len(wall)} wall faces; {len(joined)} regions joined to another's seed, "
              f"{len(unseeded)} region cells unseeded", flush=True)
    starts = {k: set(v) for k, v in wall_seed_faces.items()}
    tried = set()
    last_kept = True
    for rnd in range(0 if READ else 60):
        wall, clash = grow(starts)
        side_key, joined, unseeded = regions(wall)
        cands = []
        for f, key in wall.items():
            k = faces[f]["surface"]
            for i, _ in faces[f]["cycle"]:
                # (every arc where the wall stops at another wall: whether it goes on there, the regions decide)
                if not hit(wall, k, i):
                    continue
                for g, _ in beside[(k, i)]:
                    if g in wall:
                        continue
                    comp = frozenset(flood(wall, {g}))
                    if (key, comp) not in tried:
                        tried.add((key, comp))
                        cands.append((key, comp))
        # (where regions stay joined across two seeds and no piece across a crossing parts them: the groups of faces
        #  (joined across arcs where no wall is hit) of a surface that carries a wall, each tried as that wall; one
        #  kept so is reported, having no seed and no seeded neighbour)
        if joined and (not cands or rnd > 0 and not last_kept):
            on_surf = defaultdict(set)
            for f, key in wall.items():
                if faces[f]["surface"] >= 4:
                    on_surf[faces[f]["surface"]].add(key)
            # (only the faces on the shortest ways between two seeds the regions join: the faces a wall must be on)
            from collections import deque
            adj_c = defaultdict(list)
            for fi, F in enumerate(faces):
                if F["surface"] not in BND and fi in live and fi not in wall:
                    a, b = root((fi, 0)), root((fi, 1))
                    if a != b:
                        adj_c[a].append((b, fi))
                        adj_c[b].append((a, fi))
            cell_by_name = {}
            for _, nm_, c in seed_cell:
                cell_by_name.setdefault(nm_, c)
            on_path = set()
            for na, nb in joined:
                s_, t_ = cell_by_name.get(na), cell_by_name.get(nb)
                if s_ is None or t_ is None or s_ == t_:
                    continue
                prev = {s_: None}
                dq = deque([s_])
                while dq and t_ not in prev:
                    u = dq.popleft()
                    for v, fi in adj_c[u]:
                        if v not in prev:
                            prev[v] = (u, fi)
                            dq.append(v)
                u = t_
                while u in prev and prev[u]:
                    u, fi = prev[u]
                    on_path.add(fi)
            seen_f = set()
            for g in sorted(on_path):
                k = faces[g]["surface"]
                if g in wall or g in seen_f or k not in on_surf:
                    continue
                comp = frozenset(flood(wall, {g}))
                seen_f |= comp
                for key in sorted(on_surf[k]):
                    if (key, comp) not in tried:
                        tried.add((key, comp))
                        cands.append((key, comp))
            lone = True
        else:
            lone = False
        # (one at a time, each against the walls with those kept before it: two pieces that would each part the same
        #  two regions are not both kept)
        kept, cur, cur_joined = [], dict(wall), len(joined)
        for key, comp in cands:
            if any(fi in cur for fi in comp):
                continue
            w2 = dict(cur)
            for fi in comp:
                w2[fi] = key
            sk, j2, u2 = regions(w2)
            if len(j2) < cur_joined and all(sk[fi][0] and sk[fi][1] and sk[fi][0] != sk[fi][1] for fi in comp):
                kept.append((key, comp))
                cur, cur_joined = w2, len(j2)
                if lone:
                    report["pieces placed by the regions alone (no seed, no seeded neighbour)"].append(
                        (name_of.get(key), int(faces[next(iter(comp))]["surface"]), sorted(int(f) for f in comp)))
        print(f"  round {rnd}: {len(wall)} wall faces, {len(clash)} claimed twice; {len(joined)} regions joined to "
              f"another's seed, {len(unseeded)} region cells unseeded; {len(cands)} pieces across crossings tried, "
              f"{len(kept)} kept", flush=True)
        if not kept and not (joined and last_kept):
            break
        last_kept = bool(kept)
        for key, comp in kept:
            starts.setdefault(key, set()).update(comp)
    # (kicontic, iocontic: the mirrors carry contic's own walls, laid out by contic's exact plane arrangement; each
    #  mirror face takes the wall of the contic face holding its deepest point, found by the planes' signs there)
    if group in ("kicontic", "iocontic"):
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "f4_atlas"))
        import f4_map as F4M
        cfaces, Pl = F4M.faces_contic()
        Pl = Pl / np.linalg.norm(Pl, axis=1, keepdims=True)
        on_m = [f for f in cfaces if f["dim"] == 2 and any(f["signs"][k] == 0 for k in range(4))]
        ckeys = [k_ for _, k_ in F4M.classify([f["point"] for f in on_m], "full")]
        cm = json.load(open(os.path.join(os.path.dirname(HERE), "f4_atlas", "f4_map_contic.json")))
        cname = {t["key"]: t["id"] for t in cm["types"]}
        by_signs = {tuple(f["signs"]): cname.get(k_) for f, k_ in zip(on_m, ckeys)}
        key_by_name = {s_["name"]: s_["key"] for s_ in seeds if s_["kind"] == "wall"}
        mism, miss = [], []
        for f, F in enumerate(faces):
            if F["surface"] >= 4:
                continue
            L = np.asarray(F["loop"], float)
            cand = [np.asarray(x, float) for x in list(F.get("inner pts", [])) + list(F["probes"])]
            if not cand:
                continue
            x = max(cand, key=lambda c: float(np.min(np.linalg.norm(L - c, axis=1))))
            y = x if x[0] >= x[3] else x[::-1]
            v = Pl @ y
            sg = tuple(int(np.sign(a)) if abs(a) > 1e-10 else 0 for a in v)
            nm2 = by_signs.get(sg)
            k2 = key_by_name.get(nm2)
            if k2 is None:
                miss.append((int(f), int(F["surface"]), nm2))
                continue
            if f in wall and wall[f] != k2:
                mism.append((int(f), name_of.get(wall[f]), nm2))
            wall[f] = k2
        report["mirror faces in no named contic face"] = miss[:40]
        report["mirror faces seeded otherwise than contic's arrangement (contic's kept)"] = mism[:40]
    # (a mirror's faces no seed reaches: the shape on a mirror is the region inside it, laid on the mirror, so a face
    #  takes the wall the same region makes on the same mirror where a seed reached it; else reported)
    by_reg = defaultdict(set)
    for f, key in wall.items():
        if faces[f]["surface"] in BND and side_key.get(f, [None])[0]:
            by_reg[(faces[f]["surface"], side_key[f][0])].add(key)
    mirror_amb = []
    for f, F in enumerate(faces):
        if READ:
            break                                      # (read: a mirror face reading a region is no wall)
        if F["surface"] in BND and f in live and f not in wall and side_key[f][0]:
            ks = by_reg.get((F["surface"], side_key[f][0]), set())
            if len(ks) == 1:
                wall[f] = next(iter(ks))
            else:
                mirror_amb.append((int(f), int(F["surface"]), name_of.get(side_key[f][0]), sorted(name_of.get(k) for k in ks)))
    report["mirror faces whose region makes no wall, or two, on that mirror where seeded"] = mirror_amb[:40]
    report["faces claimed by two walls"] = [(int(f), name_of.get(a), name_of.get(b)) for f, a, b in clash][:40]
    report["regions joined to another region's seed (a wall missing between them)"] = joined
    report["region cells no seed reaches (count)"] = len(unseeded)
    for fi in wall:
        a, b = side_key[fi]
        if a is not None and a == b and faces[fi]["surface"] >= 4:
            report["wall faces with the same region on both sides"].append((int(fi), name_of.get(wall[fi]), name_of.get(a)))
    region_placed = {k for k, _, _ in seed_cell}

    # ---------------------------------------------------------------- lines
    seg_key = {}
    segs_at = defaultdict(list)
    for j, sg in enumerate(segs):
        for v in sg["ends"]:
            segs_at[v].append(j)
    for s in seeds:
        if s["kind"] != "line":
            continue
        # (the arc it lies on: within the arcs' sampling (their chords sag up to about 1e-6), on two of its surfaces)
        own = set(s["set"]) if len(s["set"]) >= 2 else None
        cand = [(W.seg_dist(s["x"], sg["pts"]), i) for i, sg in enumerate(segs)
                if (own <= set(sg["on"]) if own else len(set(s["on"]) & set(sg["on"])) >= 2)]
        if not cand or min(cand)[0] > 1e-5:
            report["line seeds on no arc"].append((s["name"], float(min(cand)[0]) if cand else None))
            continue
        i0 = min(cand)[1]
        on0 = set(segs[i0]["on"])
        need = own or on0
        todo, mine = [i0], {i0}
        while todo:
            i = todo.pop()
            for v in segs[i]["ends"]:
                # (another wall coming in at v: one of its faces there on a surface the line is not on)
                if any(faces[fj]["surface"] not in on0 for fj in at_point[v] if fj in wall):
                    continue
                for j in segs_at[v]:
                    sg = segs[j]
                    if j not in mine and (need <= set(sg["on"]) if own else set(sg["on"]) == on0):
                        mine.add(j)
                        todo.append(j)
        for i in mine:
            if i in seg_key and seg_key[i] != s["key"]:
                report["arcs claimed by two lines"].append((i, name_of.get(seg_key[i]), s["name"]))
            seg_key.setdefault(i, s["key"])

    if READ:
        # (lines read as the faces are: every arc of the map on a line's curve (its defining surfaces) read once, at
        #  its middle point; an arc reading a line shape is that line's. A line grown from its seed stops where a wall
        #  comes in, though the line can run on there)
        live_arcs = {i for fi in live for i, _ in faces[fi]["cycle"]}
        sets = [frozenset(s_["set"]) for s_ in seeds if s_["kind"] == "line" and len(s_["set"]) >= 2]
        cand = sorted(i for i in live_arcs if any(st <= set(segs[i]["on"]) for st in sets))
        ap = os.path.join(os.path.dirname(rp), os.path.basename(rp).replace("facereads", "arcreads"))
        areads = pickle.load(open(ap, "rb")) if os.path.exists(ap) else {}
        todo_a = [i for i in cand if i not in areads]
        for n0 in range(0, len(todo_a), 2000):
            part = todo_a[n0:n0 + 2000]
            mids = [np.asarray(segs[i]["pts"], float)[len(segs[i]["pts"]) // 2] for i in part]
            for i, k in zip(part, SP.classify(mids, tol=1e-9)):
                areads[i] = k
            pickle.dump(areads, open(ap, "wb"))
        n_before = len(seg_key)
        for i in cand:
            k = areads.get(i)
            if kind_of.get(k) == "line":
                seg_key[i] = k
        report["line arcs read on the lines' curves"] = f"{len(cand)} read, {len(seg_key) - n_before} added to the grown lines"

    # ---------------------------------------------------------------- points
    pt_key = {}
    live = sorted({e for sg in segs for e in sg["ends"]})
    LP = np.array([Pts[v] for v in live])
    for s in seeds:
        if s["kind"] != "point":
            continue
        d = np.linalg.norm(LP - s["x"], axis=1)
        j = int(np.argmin(d))
        if d[j] > 1e-7:
            report["point seeds on no map point"].append((s["name"], float(d[j])))
            continue
        pt_key[live[j]] = s["key"]

    # ---------------------------------------------------------------- pieces, in a4_walls' form
    pieces = []
    for key in sorted(set(wall.values())):
        fs = {f for f, k in wall.items() if k == key}
        # (its pieces: faces joined across arcs inside it)
        left = set(fs)
        while left:
            f0 = left.pop()
            comp, todo = {f0}, [f0]
            k = faces[f0]["surface"]
            while todo:
                fi = todo.pop()
                for i, _ in faces[fi]["cycle"]:
                    if hit(wall, k, i):
                        continue
                    for fj, _ in beside[(k, i)]:
                        if fj in left:
                            left.discard(fj)
                            comp.add(fj)
                            todo.append(fj)
            cnt = defaultdict(int)
            for fi in comp:
                for i, _ in faces[fi]["cycle"]:
                    cnt[i] += 1
            edges = [(i, fw) for fi in comp for i, fw in faces[fi]["cycle"] if cnt[i] == 1]
            E_ = [np.asarray(segs[i]["pts"], float) for i, _ in edges]
            cand = [np.asarray(x, float) for fi in comp for x in list(faces[fi].get("inner pts", [])) +
                    list(faces[fi]["probes"])]
            best, bd = None, -1.0
            for xx in cand:
                dd = min(W.seg_dist(xx, Q) for Q in E_) if E_ else 1.0
                if dd > bd:
                    best, bd = xx, dd
            pieces.append({"surface": k, "faces": sorted(comp), "edges": edges, "deep": best, "depth": bd,
                           "key": key, "inserted": False, "wall": True})
    # (the mirrors' faces no wall seed reaches: still the chamber's boundary, kept with the region inside)
    mirror_left = [fi for fi, F in enumerate(faces) if F["surface"] in BND and fi in live and fi not in wall]
    report["mirror faces no wall seed reaches (after the regions)"] = len(mirror_left)

    out = {"cells": {fs: root(fs) for fs in ((fi, sd) for fi in range(len(faces)) for sd in (0, 1))},
           "seed_cells": seed_cell, "wall": wall, "side_key": side_key, "seg_key": seg_key, "pt_key": pt_key, "pieces": pieces,
           "names": name_of, "kinds": kind_of, "live": live_faces}
    pickle.dump(out, open(DP(f"a4_seedsolve_{group}.pkl"), "wb"))
    by = defaultdict(int)
    for p in pieces:
        by[name_of.get(p["key"], p["key"])] += 1
    summary = {"wall faces": len(wall), "wall pieces": len(pieces),
               "wall pieces off the mirrors": sum(p["surface"] >= 4 for p in pieces),
               "wall pieces by shape": dict(sorted(by.items())),
               "regions placed": sorted({name_of.get(v) for vv in side_key.values() for v in vv if v}),
               "line arcs": len(seg_key), "lines placed": sorted({name_of.get(k) for k in seg_key.values()}),
               "points placed": sorted(name_of.get(k) for k in pt_key.values()), **report}
    # (the map against the atlas's list: every shape it names placed, nothing else)
    want = defaultdict(set)
    for k_, kd in kind_of.items():
        want[kd].add(name_of[k_])
    got = {"wall": set(by), "region": set(summary["regions placed"]), "line": set(summary["lines placed"]),
           "point": set(summary["points placed"])}
    summary["against the atlas"] = {kd: {"atlas": len(want[kd]), "placed": len(got[kd] & want[kd]),
                                         "missing": sorted(want[kd] - got[kd])} for kd in ("point", "line", "wall", "region")}
    json.dump(summary, open(DP(f"a4_seedsolve_{group}.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str)[:6000])


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
