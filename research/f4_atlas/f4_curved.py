"""The F4 domain viewer's maps of the curved F4 symmetries (kicontic, iocontic, oxitic) from their exact maps
(../a4_atlas: a4_curves -> a4_arcs -> a4_exactmap -> a4_walls exact -> a4_exactpieces), as f4_map_<group>.json in the
A4 maps' layout (../a4_atlas/a4_snub.build), for ../a4_atlas/build_page.py f4.

The map's coordinates are exactspec's b: the chamber's betas for kicontic and iocontic; for oxitic, whose domain is
two chambers' worth, the tetrahedron T = C u r1 C u r4 C u r1 r4 C, b = (beta2, beta1 + beta2, beta3, beta3 + beta4)
(beta = M b, exactspec's M). T is drawn in the gnomonic chart at its own centre, as the chamber is.

  * walls: the exact wall pieces off the domain's faces, each meshed inside its exact loop; on the domain's faces the
    pieces reading a wall (contic's walls on the mirrors, under kicontic and iocontic);
  * each region's shell: the wall pieces either side of it and the domain-face pieces on its side;
  * lines: the traced arcs reading a line shape; edges: the other arcs where walls meet;
  * points: the map's points reading a point shape;
  * names: the atlas's shapes (exactspec.f4_shapes) read at their seeds; their examples there (and their images
    under the group's symmetries of the domain).

    python f4_curved.py kicontic iocontic [oxitic]
"""
from __future__ import annotations

import itertools
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A4 = os.path.join(ROOT, "a4_atlas")
sys.path.insert(0, A4)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
sys.path.insert(0, HERE)
import f4_map as F4M  # noqa: E402
from a4_map import parse_sig, r5  # noqa: E402


def frame(Mb):
    """The gnomonic chart of the domain whose corners are the betas M e_k, at its centre (f4_map.frame when M = I)."""
    corners = (F4M.RI @ Mb).T
    corners = corners / np.linalg.norm(corners, axis=1)[:, None]
    c = corners.sum(0)
    c /= np.linalg.norm(c)
    z = corners[0] - (corners[0] @ c) * c
    z /= np.linalg.norm(z)
    x = corners[3] - (corners[3] @ c) * c - (corners[3] @ z) * z
    x /= np.linalg.norm(x)
    y = np.linalg.svd(np.vstack([c, z, x]))[2][-1]
    if np.linalg.det(np.vstack([x, y, z, c])) * np.linalg.det(np.vstack([*F4M.F, F4M.C])) < 0:
        y = -y
    return c, np.vstack([x, y, z])


BETA_OF_B = {"oxitic": ["β2", "β1 + β2", "β3", "β3 + β4"]}


FILL_FACES = False      # (fill each region's part of the domain's faces: closes the shells, for testing)


def build(group):
    import a4_walls as W
    import exactspec
    SP = exactspec.get(group)
    Mb = np.asarray(SP.M, float)
    C, F = frame(Mb)

    def beta(b):
        return Mb @ np.clip(np.asarray(b, float), 0, None)

    def chart(b):
        s = F4M.RI @ beta(b)
        return F @ (s / (s @ C))

    chartv = lambda V: [r5(chart(v)) for v in V]   # noqa: E731
    DOM = None
    if group == "oxitic":               # (oxitic's domain, the tetrahedron e1, e2, e3, centre: a4_dbview.Domain)
        from a4_dbview import Domain, DomainFull, DomainF4
        # (F4_DOMAIN=full: the two chambers C and r4 C, T n {b2 >= b1}; F4_DOMAIN=half: T n {b2 >= b4}; else the
        #  one-chamber domain. Arcs are labelled in A = T n {b2 >= b4}, where the map's data are read)
        DOM = {"full": DomainF4, "half": DomainFull}.get(os.environ.get("F4_DOMAIN"), Domain)(group)
        LAB = DomainFull(group) if isinstance(DOM, DomainF4) else DOM

    def into_A(y):
        """A point of T carried into the domain by the half-turn (one of three, each keeping every shape) that makes
        its b4 the smallest coordinate."""
        y = np.asarray(y, float)
        return DOM.into(y) if DOM else y

    def mesh_in(m):
        """A mesh (T coordinates) cut to the domain, in the chart."""
        V, Fa = (m["verts"], [list(map(int, t_)) for t_ in m["faces"]])
        if DOM:
            V, Fa = DOM.clip_mesh(V, Fa)
        return {"verts": chartv(V), "faces": Fa}

    def line_in(Q, with_copy=False):
        """A polyline (T coordinates) cut to the domain: its runs, in the chart (with_copy: with the copy each is in)."""
        Q = Q[:: max(1, len(Q) // 40)] + [Q[-1]]
        runs = DOM.clip_line(Q, with_copy=True) if DOM else [(0, Q)]
        out = [(gi, chartv(r)) for gi, r in runs if len(r) > 1]
        return out if with_copy else [r for _, r in out]
    BNDF = [f[0] for f in DOM.FACES] if DOM else [0, 1, 2, 3]   # (the surfaces the frame's faces lie on, in order)
    X = pickle.load(open(DP(f"a4_pieces_{group}_exact.pkl"), "rb"))
    if DOM:
        turn_labels(X, LAB)
        grow_labels(X, SP, LAB)
    sub, order = F4M.SUBS[group], F4M.ORDER[group]
    # the names: the atlas's shapes read at their seeds put exactly on their sets (a4_walls.dims_of_f4)
    dim, name = W.dims_of_f4(group, SP)
    if DOM:
        for k in read_labels(X, LAB, group, {sg["key"] for sg in X["segments"] if sg.get("key")} |
                             {k for k, v in dim.items() if v == "line"}):
            dim[k] = "line"             # (a line the atlas did not have: a shape of the map's own)
    if DOM:
        nsplit = split_at_walls(X, SP, {k for k, v in dim.items() if v == "line"})
        print(f"  {group}: {nsplit} line arcs split where a wall crosses them", flush=True)
    # every key the map holds, with a point of it (to read its signature) and its kind where the atlas names none
    rep, kind_seen = {}, defaultdict(set)
    for F_ in X["faces"]:
        rep.setdefault(F_["key"], F_["inner"])
        kind_seen[F_["key"]].add("wall")
        for r in F_["sides"]:
            if r is not None:
                kind_seen[r].add("region")
    for sg in X["segments"]:
        mid = sg["pts"][len(sg["pts"]) // 2]
        rep.setdefault(sg["key"], mid)
        kind_seen[sg["key"]].add("line")
    # (a region's point: a step off a wall piece it borders, on its side)
    import a4_exact as E
    import a4_pieces as P
    surfs = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    for F_ in X["faces"]:
        x = np.asarray(F_["inner"], float)
        k = F_["surface"]
        for side, r in enumerate(F_["sides"]):
            if r is None or r in rep:
                continue
            if k < 4:
                y = x.copy()
                y[k] += 1e-4
            else:
                y = np.clip(x + (1 if side == 0 else -1) * 1e-4 * P.normal(surfs[k], x), 0, None)
            rep[r] = y / y.sum()
    # (a point shape is no wall piece, region or arc of the map: it is read at its atlas seed)
    seeds = defaultdict(list)
    for nm_, kind, x in exactspec.f4_shapes(group):
        seeds[nm_].append(np.asarray(x, float) / np.sum(x))
    # (every named shape's signature read at its atlas seed, not at a point of the map)
    for k, d in dim.items():
        if seeds.get(name.get(k, "")):
            rep[k] = seeds[name[k]][0]
    rank = {"point": 0, "line": 1, "wall": 2, "region": 3}
    # (a key the atlas does not list is a shape only where it fills a wall piece or a region; an arc reading such a
    #  key is an edge of the map, where walls meet)
    keys = sorted(k for k in rep if k is not None and (k in dim or kind_seen[k] & {"wall", "region"}))
    for k in keys:
        if k not in dim:
            dim[k] = max(kind_seen[k], key=lambda d: rank[d])
    # (the atlas's example seeds of each named shape, in b, above; read again below: kept where they read the shape)
    print(f"  {group}: {len(keys)} keys; reading their signatures", flush=True)
    lab = F4M.classify([beta(rep[k]) for k in keys], sub, 1e-7)
    sig = {}
    for k, (s_, kk) in zip(keys, lab):
        sig[k] = s_
        if kk != k:
            print(f"  {group}: the point of {k} reads {kk}", flush=True)
    DEG = {"region": 3, "wall": 2, "line": 1, "point": 0}
    types = []
    for k in keys:
        nm_ = name.get(k, "")
        p = parse_sig(sig[k]) or {}
        tid = nm_ or f"{dim[k]}_{k[:6]}"
        types.append({"id": tid, "name": F4M.FULL.get(nm_, ("", ""))[0], "dim": dim[k], "group": dim[k] + "s",
                      "key": k, "sig": sig[k], **p, "degrees": DEG[dim[k]], "pieces": 0, "locus": "", "bounds": [],
                      "separates": [], "mirrors": [], "symbol": "circle" if p.get("vertices") == order else "diamond"})
    cnt, seen = Counter(t["id"] for t in types), Counter()
    for t in types:
        if cnt[t["id"]] > 1:
            seen[t["id"]] += 1
            t["id"] = f"{t['id']}_{seen[t['id']]}"
    T = {t["key"]: t for t in types}
    # walls and the regions' shells
    walls, shells_tri, sep, mirrors = [], defaultdict(list), defaultdict(set), defaultdict(set)
    wallT = {}                          # (a wall piece's points in T coordinates, exact, for its seed)
    wallSrc = {}                        # (the exact face (and copy) each drawn piece comes from)
    if DOM:                             # (each wall triangle beside the regions read just off it: f4_pieceread)
        from a4_dbview import region_lookup, triangle_sides
        import sympy as sp_
        LOOK = region_lookup(group)
        FN = {}

        def surf_fns(k):                # (a surface's function and gradient, in T coordinates)
            if k not in FN:
                FN[k] = (sp_.lambdify([exactspec.B], SP.exprs[k], "numpy"),
                         sp_.lambdify([exactspec.B], [sp_.diff(SP.exprs[k], b_) for b_ in exactspec.B], "numpy"))
            return FN[k]
    for F_ in X["faces"]:
        t = T[F_["key"]]
        on_face = F_["surface"] in BNDF
        if DOM and t["dim"] == "wall":
            t["pieces"] += 1
            if on_face:
                mirrors[t["key"]].add(BNDF.index(F_["surface"]))
            # (the face drawn part by part: the exact data cut it along every curve where another wall crosses it,
            #  so each part's edges follow those curves exactly; a part's sides are the regions most of its own
            #  triangles read just off it, by area)
            for pt in (F_.get("parts") or [{"mesh": F_["mesh"]}]):
                Vt, Ft = DOM.clip_mesh(pt["mesh"]["verts"], [list(map(int, t_)) for t_ in pt["mesh"]["faces"]])
                if not Ft:
                    continue
                VV = np.asarray(chartv(Vt), float)
                FF = np.asarray(Ft, int)
                ar = np.linalg.norm(np.cross(VV[FF[:, 1]] - VV[FF[:, 0]], VV[FF[:, 2]] - VV[FF[:, 0]]), axis=1) / 2
                if ar.sum() < 1e-6:
                    continue            # (a sliver of no area, along an edge of the domain: no wall there)
                # (a part may lie in two copies in the domain (a fold between them): each connected piece by itself)
                comp = list(range(len(Vt)))

                def root(x):
                    while comp[x] != x:
                        comp[x] = comp[comp[x]]
                        x = comp[x]
                    return x
                for f_ in Ft:
                    for q in f_[1:]:
                        comp[root(q)] = root(f_[0])
                pieces = defaultdict(list)
                for k_, f_ in enumerate(Ft):
                    pieces[root(f_[0])].append(k_)
                sides = triangle_sides(Vt, Ft, LOOK, DOM, *surf_fns(F_["surface"]))
                for ks in pieces.values():
                    vote = Counter()
                    for k_ in ks:
                        vote[sides[k_]] += ar[k_]
                    sd = max(vote, key=vote.get)
                    fs = [Ft[k_] for k_ in ks if ar[k_] > 0]
                    if not fs or sum(ar[k_] for k_ in ks) < 1e-6:
                        continue
                    used = sorted({v for f_ in fs for v in f_})
                    re_ = {v: i for i, v in enumerate(used)}
                    walls.append({"id": t["id"], "verts": [list(VV[v]) for v in used],
                                  "faces": [[re_[v] for v in f_] for f_ in fs]})
                    wallT[len(walls) - 1] = np.asarray([Vt[v] for v in used], float)
                    wallSrc[len(walls) - 1] = (id(F_), None)
                    if len(sd) == 2 and sd[0] == sd[1]:
                        continue        # (a wall inside one region: no part of its boundary)
                    for r in sd:
                        if r in T and T[r]["dim"] == "region":
                            sep[t["key"]].add(T[r]["id"])
                            shells_tri[r].append(len(walls) - 1)
            continue
            groups = defaultdict(list)
            for f_, sd in zip(Ft, triangle_sides(Vt, Ft, LOOK, DOM, *surf_fns(F_["surface"]))):
                groups[sd].append(f_)
            for sd, fs in groups.items():
                used = sorted({v for f_ in fs for v in f_})
                re_ = {v: i for i, v in enumerate(used)}
                vv = chartv([Vt[v] for v in used])
                ff = [[re_[v] for v in f_] for f_ in fs]
                VV = np.asarray(vv, float)
                ff = [f_ for f_ in ff if np.linalg.norm(np.cross(VV[f_[1]] - VV[f_[0]], VV[f_[2]] - VV[f_[0]])) > 1e-10]
                ar = sum(np.linalg.norm(np.cross(VV[f_[1]] - VV[f_[0]], VV[f_[2]] - VV[f_[0]])) / 2 for f_ in ff)
                if not ff or ar < 1e-6:
                    continue            # (a sliver of no area, along an edge of the domain: no wall there)
                walls.append({"id": t["id"], "verts": vv, "faces": ff})
                wallT[len(walls) - 1] = np.asarray([Vt[v] for v in used], float)
                if len(sd) == 2 and sd[0] == sd[1]:
                    continue            # (a wall inside one region: no part of its boundary)
                for r in sd:
                    if r in T and T[r]["dim"] == "region":
                        sep[t["key"]].add(T[r]["id"])
                        shells_tri[r].append(len(walls) - 1)
            continue
        mesh = mesh_in(F_["mesh"])
        if t["dim"] == "wall":
            t["pieces"] += 1
            if on_face:
                mirrors[t["key"]].add(BNDF.index(F_["surface"]))
            # (a piece off the mirrors drawn face by face, each face in the shells of the regions it lies beside: a
            #  piece runs on across a wall crossing it, and the regions beside it change there)
            parts = F_.get("parts") if not on_face else None
            if not parts:
                parts = [{"sides": F_["sides"], "mesh": F_["mesh"]}]
            for pt in parts:
                pm = mesh if len(parts) == 1 and pt["mesh"] is F_["mesh"] else mesh_in(pt["mesh"])
                if not pm["faces"]:
                    continue
                walls.append({"id": t["id"], **pm})
                for r in pt["sides"]:
                    if r in T and T[r]["dim"] == "region":
                        sep[t["key"]].add(T[r]["id"])
                        if not on_face:
                            shells_tri[r].append(len(walls) - 1)
        if on_face and not DOM and F_["sides"][0] in T and T[F_["sides"][0]]["dim"] == "region":
            shells_tri[F_["sides"][0]].append(mesh)
    if DOM:                             # (a wall whose copy under a half-turn lies in a face of the domain, a fold or a
        #                                    mirror, where the domain's own data have none of it: megwosbitic's plane
        #                                    b1 = b3 turned into the one-chamber domain's fold b2 = b4)
        from a4_dbview import clip_mesh as clip1
        Cn = np.asarray(DOM.CORNERS, float)
        fplanes = []
        for fi_, (_, _, lp) in enumerate(DOM.FACES):
            n_ = np.linalg.svd(Cn[list(lp)])[2][-1]
            fplanes.append((fi_, n_ / np.linalg.norm(n_)))
        halves = [(lambda k: (lambda v: np.asarray(v, float)[k] + 1e-12))(k) for k in range(4)] + \
                 [(lambda c: (lambda v: np.asarray(v, float) @ np.asarray(c, float) + 1e-12))(c) for c in DOM.CUT_VECS]
        #   (+1e-12: a copy lying in a face is kept whole, not cut at random by rounding)
        cen_dom = Cn.mean(0)
        have = defaultdict(lambda: [[], []])
        for w in walls:
            V_ = np.asarray(w["verts"], float).reshape(-1, 3)
            h_ = have[w["id"]]
            o_ = sum(len(v) for v in h_[0])
            h_[0].append(V_)
            h_[1].append(np.asarray(w["faces"], int).reshape(-1, 3) + o_)
        added = Counter()
        for F_ in X["faces"]:
            t = T.get(F_["key"])
            if t is None or t["dim"] != "wall":
                continue
            V0_ = np.asarray(F_["mesh"]["verts"], float)
            V0_ = V0_ / V0_.sum(1, keepdims=True)
            Fa0 = [list(map(int, f_)) for f_ in F_["mesh"]["faces"]]
            for g in ([1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]):
                Vg = V0_[:, g]
                for fi_, n_ in fplanes:
                    if np.abs(Vg @ n_).max() > 1e-9:
                        continue        # (the copy does not lie in this face)
                    Vc, Fc = list(Vg), Fa0
                    for h in halves:
                        Vc, Fc = clip1(Vc, Fc, h)
                        if not Fc:
                            break
                    if not Fc:
                        continue
                    Vc = np.asarray(Vc, float)
                    cen = Vc[np.asarray(Fc)].mean(1)
                    h_ = have[t["id"]]
                    if h_[0]:           # (already drawn there, from the domain's own data or an earlier copy)
                        dd = shell_dist(np.vstack(h_[0]), np.vstack(h_[1]), np.asarray(chartv(cen), float))
                        keep = dd > 1e-6     # (only what lies on a piece already drawn: an exact duplicate)
                    else:
                        keep = np.ones(len(Fc), bool)
                    if keep.sum() < 3:
                        continue
                    Fk = [f_ for f_, k_ in zip(Fc, keep) if k_]
                    reg = LOOK(DOM.to_data(cen[keep] + 1e-7 * (cen_dom - cen[keep])))
                    by = defaultdict(list)
                    for f_, r in zip(Fk, reg):
                        by[r].append(f_)
                    for r, fs in by.items():
                        Vcc = np.asarray(chartv(Vc), float)
                        if sum(np.linalg.norm(np.cross(Vcc[f_[1]] - Vcc[f_[0]], Vcc[f_[2]] - Vcc[f_[0]])) / 2
                               for f_ in fs) < 1e-6:
                            continue    # (a sliver of no area)
                        used = sorted({v for f_ in fs for v in f_})
                        re_ = {v: i for i, v in enumerate(used)}
                        wallT[len(walls)] = np.asarray([Vc[v] for v in used], float)
                        wallSrc[len(walls)] = (id(F_), (tuple(g), fi_))
                        walls.append({"id": t["id"], "verts": chartv([Vc[v] for v in used]),
                                      "faces": [[re_[v] for v in f_] for f_ in fs]})
                        h_[0].append(np.asarray(walls[-1]["verts"], float))
                        h_[1].append(np.asarray(walls[-1]["faces"], int) + sum(len(v) for v in h_[0][:-1]))
                        mirrors[t["key"]].add(fi_)
                        added[t["id"]] += len(fs)
                        if r in T and T[r]["dim"] == "region":
                            sep[t["key"]].add(T[r]["id"])
                            shells_tri[r].append(len(walls) - 1)
        if added:
            print(f"  {group}: walls added from their copies lying in the domain's faces: {dict(added)}", flush=True)
    if DOM:                             # (the folds have no faces of the map: each region's part of them; on a
        #                                    mirror, the parts no wall of the map covers, where a region runs up to it)
        from a4_dbview import cut_caps, wall_cover
        from a4_dbview import PLANES
        covers = {s_: wall_cover([F_["mesh"] for F_ in X["faces"] if F_["surface"] == s_ and F_["key"] in T
                                  and T[F_["key"]]["dim"] == "wall"], s_) for s_ in PLANES}

        def cover_at(P):                # (a point of a face of the domain, read at its image in A: covered where a wall
            #                              of the map lies in a plane through it, a mirror or an F4 mirror between chambers)
            Pd = DOM.to_data(P)
            Pn = Pd / Pd.sum(1, keepdims=True)
            out = np.zeros(len(Pd), bool)
            for s_, (c_, _) in PLANES.items():
                on = np.abs(Pn @ np.asarray(c_, float)) < 1e-9
                if on.any():
                    out[on] |= covers[s_](Pd[on])
            return out
        caps = defaultdict(list)
        for sf, _, lp in DOM.FACES:
            if FILL_FACES is False:         # (no face of the domain is an edge of a region: it goes on past it, turned
                continue                    #  at a fold, mirrored at a mirror; left open)
            cov = cover_at
            for r, tl in cut_caps(group, DOM, lp, covered=cov).items():
                caps[r] += tl
        for r, tl in caps.items():
            if r in T and T[r]["dim"] == "region":
                vi = {}
                for t_ in tl:
                    for q in t_:
                        vi.setdefault(tuple(np.round(q, 12)), len(vi))
                Vc = [np.array(q) for q in vi]
                shells_tri[r].append({"verts": chartv(Vc),
                                      "faces": [[vi[tuple(np.round(q, 12))] for q in t_] for t_ in tl]})
    shells = {}
    for r, parts in shells_tri.items():
        V, Fa, Wi = [], [], []
        for m in parts:
            if isinstance(m, int):
                Wi.append(m)
                continue
            o = len(V)
            V += m["verts"]
            Fa += [[a + o for a in f] for f in m["faces"]]
        shells[T[r]["id"]] = {"verts": V, "faces": Fa, "walls": sorted(set(Wi)), "edges": []}
    for t in types:
        t["separates"] = sorted(sep.get(t["key"], ()))
        t["mirrors"] = sorted(mirrors.get(t["key"], ()))
    # lines (by their runs: segments joined at shared points), and the edges where walls meet
    lines, edges, runs, seen_runs = [], [], defaultdict(dict), set()
    for sg in X["segments"]:
        Q = [np.asarray(q, float) for q in sg["pts"]]
        if np.linalg.norm(np.diff(np.array(Q), axis=0), axis=1).sum() < 1e-5:
            continue
        rrc = line_in(Q, with_copy=True)
        if not rrc:
            continue
        rr = [r for _, r in rrc]
        pts = rr[0]
        t = T.get(sg["key"])
        if t is not None and t["dim"] == "line":
            for gi, pts_ in rrc:
                sig = (t["id"], frozenset(map(tuple, pts_)))
                if sig in seen_runs:
                    continue            # (an arc on the plane between the copies: both copies give it; drawn once)
                seen_runs.add(sig)
                lines.append({"id": t["id"], "pts": pts_, "copy": gi})
            par = runs[t["key"]]

            def root(a):
                while par.setdefault(a, a) != a:
                    a = par[a]
                return a
            a, b = sg["ends"]
            par[root(a)] = root(b)
        elif sg.get("edge") and len([k for k in sg["on"] if k < 4]) < 2:
            edges.append({"pts": pts, "hover": "an edge of the map: " + " and ".join(
                X["surfaces"][k] for k in sorted(sg["on"])[:3])})
    for k, par in runs.items():
        T[k]["pieces"] = sum(1 for a in par if par[a] == a)
    # points: the map's points reading a point shape
    live = sorted({e for sg in X["segments"] for e in sg["ends"]})
    print(f"  {group}: reading {len(live)} map points", flush=True)
    # (from the seed solve, where there is one: the map point at each point shape's seed; else each point read)
    ssp = DP(f"a4_seedsolve_{group}.pkl")
    if os.path.exists(ssp):
        from a4_dbview import narrow
        pk = narrow(group, pickle.load(open(ssp, "rb")), pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb")))["pt_key"]
        plab = [pk.get(v) for v in live]
    else:
        plab = SP.classify([X["points"][v] for v in live])
    points, unl, pseen = [], Counter(), set()
    for v, kk in zip(live, plab):
        if kk in T and T[kk]["dim"] == "point":
            y = into_A(X["points"][v])
            if (kk, tuple(np.round(y / np.sum(y), 7))) in pseen:
                continue
            pseen.add((kk, tuple(np.round(y / np.sum(y), 7))))
            b = beta(y)
            points.append({"id": T[kk]["id"], "q": r5(chart(y)), "beta": F4M.beta_text(b),
                           "seed": F4M.seed_text(b)})
        elif kk is not None and kk not in T:
            unl[kk] += 1
    # examples: the atlas's seeds (and their images under the domain's symmetries) where they read their shape
    imgs = [lambda b: b] + [(lambda p: (lambda b: np.asarray(b)[p]))(perm) for perm in (SP.syms or [])]
    if DOM:                             # (a point near the middle of each shape's piece in the domain, read again
        #                                    below: kept where it reads its shape; the atlas's seeds where none does)
        from a4_dbview import centres
        Tk = {t["key"]: t for t in types}
        cand = [(Tk[k], tuple(y)) for k, y in centres(group, X, {k for k, t in Tk.items() if t["dim"] == "line"}, DOM,
                                                    chart=lambda Y: np.array([chart(y) for y in np.atleast_2d(Y)]))
                if k in Tk and Tk[k]["dim"] == "region"]
        # (a wall's markers: one in the middle of each piece of it as drawn, from the drawn pieces themselves)
        cand += [(Tk[k], tuple(y)) for k, y in wall_seeds(walls, wallT, {t["id"]: t["key"] for t in types}, wallSrc,
                                                             folds={i for i, (k_, _, _) in enumerate(DOM.FACES) if k_ is None} if DOM else set())]
        # (a line's markers: one at the middle of each of its curves as drawn in the domain (its arcs joined end to
        #  end), so every copy of it in the domain has one; each moved onto the exact arc there, so its seed is a
        #  point of the line itself)
        Pb = F4M.RI @ Mb
        line_stops = piece_stops(lines, dom_chart_planes(DOM, chart), [
            (np.asarray(chart(np.asarray(DOM.CORNERS[3], float)), float), np.asarray(chart(np.asarray(a_, float)), float))
            for a_, _ in getattr(DOM, "AXES", [])])

        def chart_rows(Y):
            S_ = np.clip(Y, 0, None) @ Pb.T
            return (S_ / (S_ @ C)[:, None]) @ F.T
        for t in types:
            if t["dim"] != "line":
                continue
            Y = []
            for sg in X["segments"]:
                if sg.get("key") == t["key"]:
                    Q = np.asarray(sg["pts"], float)
                    Q = Q / Q.sum(1, keepdims=True)
                    for g in DOM.GENS:
                        Y.append(Q[:, g])
            if not Y:
                continue
            Y = np.vstack(Y)
            Y = Y[DOM.inside_rows(Y)] if hasattr(DOM, "inside_rows") else Y
            if not len(Y):
                continue
            from scipy.spatial import cKDTree
            tree = cKDTree(chart_rows(Y))
            for cv in [c_ for gi in range(len(DOM.GENS)) for c_ in join_runs(
                    [{"line": t["id"], "pts": ln["pts"]} for ln in lines if ln["id"] == t["id"] and ln.get("copy", 0) == gi],
                    stop=line_stops)]:
                #   (each piece of the line by itself: the curves of each copy in the domain, cut wherever another
                #    line, a face of the domain or a half-turn's axis meets them, so a curve and its mirror copy
                #    each get their own seed)
                P_ = np.asarray(cv["pts"], float)
                cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]
                if cum[-1] < 1e-4:
                    continue
                j = min(max(int(np.searchsorted(cum, cum[-1] / 2)), 1), len(P_) - 1)
                u = (cum[-1] / 2 - cum[j - 1]) / max(cum[j] - cum[j - 1], 1e-30)
                _, k = tree.query(P_[j - 1] + (P_[j] - P_[j - 1]) * u)
                cand.append((t, tuple(Y[k])))
        ncen = len(cand)
        have = {t["id"] for t, _ in cand}
        cand += [(t, tuple(y)) for t in types if t["id"] not in have for x in seeds.get(t["id"].split("_")[0], [])
                 for y in DOM.images(np.asarray(x, float))]
    else:
        cand = [(t, y) for t in types for x in seeds.get(t["id"].split("_")[0], [])
                for y in {tuple(np.round(im(x), 15)) for im in imgs}]
    chk = SP.classify([np.asarray(y) for _, y in cand]) if cand else []
    examples, got = [], Counter()
    for i, ((t, y), kk) in enumerate(zip(cand, chk)):
        if kk != t["key"] and not (DOM and i < ncen and t["dim"] == "line"):
            continue          # (a line's middle from its own exact arcs stands: a point on a curve reads unsteadily)
        b = beta(y)
        examples.append({"id": t["id"], "q": r5(chart(y)), "beta": F4M.beta_text(b), "seed": F4M.seed_text(b)})
        if not got[t["id"]]:
            t["seed"], t["beta"], t["example"] = F4M.seed_text(b), F4M.beta_text(b), (
                exactspec.SEED_HOW.get(group, {}).get(t["id"].split("_")[0]) or (
                ("a point near the middle of its piece in the domain" if DOM else
                 "central seed (the deepest point of the region)" if t["dim"] == "region" else "the atlas's seed")))
        got[t["id"]] += 1
    for t in types:
        if t["id"] not in got:          # (no atlas seed: the point the map read it at)
            y = into_A(rep[t["key"]])
            b = beta(y)
            t["seed"], t["beta"], t["example"] = F4M.seed_text(b), F4M.beta_text(b), "a point of the map"
            examples.append({"id": t["id"], "q": r5(chart(y)), "beta": t["beta"], "seed": t["seed"]})
    rng = np.random.default_rng(3)
    R_ = rng.dirichlet([1, 1, 1, 1], 1000)
    if DOM:                             # (points of the shown volumes only: the domain's corners mixed)
        R_ = rng.dirichlet([1, 1, 1, 1], 1000) @ DOM.CORNERS
    frac = Counter(SP.classify(list(R_), tol=1e-9))
    for t in types:
        if t["dim"] == "region":
            pc = 100 * frac.get(t["key"], 0) / len(R_)
            t["where"] = (f"region ({pc:.1f}% of the domain)" if pc >= 0.05 else
                          "region (under 0.1% of the domain: thin)")
        else:
            t["where"] = t["dim"] + (f" ({t['pieces']} pieces)" if t["pieces"] > 1 else "") + (
                " on the domain's faces" if t["mirrors"] and t["dim"] == "wall" else "")
    bn = BETA_OF_B.get(group, [f"β{k + 1}" for k in range(4)])
    if DOM:                             # (the map's own domain, not the tetrahedron T of four chambers)
        dom = {"verts": [r5(chart(e)) for e in DOM.CORNERS],
               "labels": DOM.LABELS,
               "edges": [list(e) for e in itertools.combinations(range(4), 2)],
               "faces": [{"loop": list(lp), "name": nm_,
                          "kind": "mirror" if k_ is not None else "fold", "ids": []} for k_, nm_, lp in DOM.FACES]}
    else:
        dom = {"verts": [r5(chart(e)) for e in np.eye(4)], "edges": [list(e) for e in itertools.combinations(range(4), 2)],
               "faces": [{"loop": [i for i in range(4) if i != k], "name": f"the mirror {bn[k]} = 0", "kind": "mirror",
                          "ids": []} for k in range(4)]}
    order_ = {"region": 0, "wall": 1, "line": 2, "point": 3}
    types.sort(key=lambda t: (order_[t["dim"]], -(t.get("vertices") or 0), t["id"]))
    seen_ex, uniq_ex = set(), []        # (a shape's marker once at each spot: a corner point is found more than once)
    for e in examples:
        k_ = (e["id"], tuple(np.round(e["q"], 4)))
        if k_ not in seen_ex:
            seen_ex.add(k_)
            uniq_ex.append(e)
    examples = uniq_ex
    out = {"group": group, "order": order, "domain": dom, "types": types, "walls": walls, "lines": lines,
           "edges": edges, "points": points, "examples": examples, "shells": shells, "exact": True,
           "unlisted": sum(unl.values())}
    if DOM:                             # (the half-turns' axes: from the centre across the fold each turns)
        out["axes"] = [{"pts": [r5(chart(DOM.CORNERS[3])), r5(chart(np.asarray(a, float)))], "name": nm_}
                       for a, nm_ in DOM.AXES]
        out["axes"] = axes_off_lines(out["axes"], lines)
        dom["frame"] = [a["pts"] for a in axes_off_lines(
            [{"pts": [dom["verts"][i], dom["verts"][j]], "name": ""} for i, j in dom["edges"]], lines)]
        out["inner"] = [{"pts": [r5(chart(np.asarray(q, float))) for q in (a, b, c, a)], "name": nm_}
                        for a, b, c, nm_ in getattr(DOM, "INNER", [])]
    # the outlines of the walls and regions, from the exact arcs (the seed solve's pieces and cells): a wall's, the
    # arcs bounding its pieces (one shared by two of its own pieces, where another wall crosses it, is inside it); a
    # region's, the arcs where its shell turns from one surface, or one wall, to another. Each arc named by the line
    # the seed solve grew along it, else drawn as walls meeting. The chamber's own edges are left to the frame.
    ssp = DP(f"a4_seedsolve_{group}.pkl")
    if os.path.exists(ssp) and not DOM:     # (in a domain: shells_outlines, below)
        SS = pickle.load(open(ssp, "rb"))
        if os.path.exists(DP(f"a4_signmap_{group}.pkl")):   # (exact wall sides, f4_signmap)
            SS["side_key"] = {**SS["side_key"], **pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))["side_key"]}
        EX = pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb"))
        from a4_dbview import narrow
        SS = narrow(group, SS, EX)           # (the closed database's domain, where there is one: f4_atlasdb)
        sg4, fc4 = EX["segments"], EX["faces"]

        def lab(i):                     # (the arc's own label: its reading where there is one, as the lines have)
            t_ = T.get(X["segments"][i].get("key") if DOM else SS["seg_key"].get(i))
            return t_["id"] if t_ and t_["dim"] == "line" else ""

        def apts(i):                    # (every run of the arc in the domain: one may come by a half-turn)
            Q = [np.asarray(q, float) for q in sg4[i]["pts"]]
            return line_in(Q)
        frame_arc = lambda i: sum(m < 4 for m in sg4[i]["on"]) >= 2   # noqa: E731
        ol = {}
        by_id = defaultdict(Counter)
        for p in SS["pieces"]:
            t_ = T.get(p["key"])
            if t_ and t_["dim"] == "wall":
                for i, _ in p["edges"]:
                    by_id[t_["id"]][i] += 1
        for wid, cnt in by_id.items():
            ol[wid] = [{"line": lab(i), "pts": r_} for i, c in cnt.items() if c == 1 and not frame_arc(i)
                       for r_ in apts(i)]
        beside4 = defaultdict(list)
        for fi, FF in enumerate(fc4):
            for i, _ in FF["cycle"]:
                beside4[i].append(fi)
        shell = defaultdict(set)
        for fi, FF in enumerate(fc4):
            sk = SS["side_key"].get(fi, [None, None])
            # (a face of the map's boundary (a mirror's, or oxitic's beta1 = 0) has no region on its side 1)
            if fi not in SS["wall"] and sk[0] and sk[1] is None:
                shell[sk[0]].add(fi)
            elif fi in SS["wall"]:
                for r in sk:
                    if r:
                        shell[r].add(fi)
        for r, fs in shell.items():
            t_ = T.get(r)
            if not t_ or t_["dim"] != "region":
                continue
            arcs = {i for fi in fs for i, _ in fc4[fi]["cycle"]}
            keep = []
            for i in sorted(arcs):
                if frame_arc(i):
                    continue
                mine = [fj for fj in beside4[i] if fj in fs]
                surf = {fc4[fj]["surface"] for fj in mine}
                wk = {SS["wall"].get(fj, ("m", fc4[fj]["surface"])) for fj in mine}
                if len(surf) > 1 or len(wk) > 1:
                    keep += [{"line": lab(i), "pts": r_} for r_ in apts(i)]
            ol[t_["id"]] = keep
        out["outlines"] = ol
    if DOM:                             # (outlines from the drawn surfaces themselves: shells_outlines)
        out["outlines"] = shells_outlines(out, reader=exact_reader(group, dom=DOM))
    fill_bounds(out)
    path = os.environ.get("F4_OUT") or os.path.join(HERE, f"f4_map_{group}.json")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print(f"{path}: {len(types)} shapes ({dict(Counter(t['dim'] for t in types))}), {len(walls)} wall pieces, "
          f"{len(lines)} line arcs, {len(edges)} edges, {len(points)} points, {len(examples)} examples; "
          f"unnamed: {[t['id'] for t in types if not t['name']]}; map points of no listed shape: {len(unl)} keys",
          flush=True)


def turn_labels(X, DOM, step=2e-4, tol=4e-4):
    """Line arcs the reading left unlabelled, labelled by the map's half-turns (each keeps every shape): an arc in the
    domain all of whose points' images under one half-turn lie on the arcs of one line is that line."""
    from scipy.spatial import cKDTree
    P, K = [], []
    for sg in X["segments"]:
        if sg.get("key") is None:
            continue
        Q = np.asarray(sg["pts"], float)
        for a, b in zip(Q[:-1], Q[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            P += [a + (b - a) * t for t in np.arange(n) / n]
            K += [sg["key"]] * n
        P.append(Q[-1])
        K.append(sg["key"])
    tree = cKDTree(np.array(P))
    got = Counter()
    for sg in X["segments"]:
        if sg.get("key") is not None:
            continue
        Q = np.asarray(sg["pts"], float)
        if not DOM.inside_rows(Q, 1e-9).any():
            continue
        for perm in DOM.V4[1:]:
            d, j = tree.query(Q[:, perm])
            ks = {K[i] for i in j}
            if d.max() < tol and len(ks) == 1:
                sg["key"] = ks.pop()
                got[sg["key"]] += 1
                break
    print(f"  line arcs labelled by the half-turns: {dict(got)}", flush=True)


def grow_labels(X, SP, DOM, rounds=20):
    """Lines followed on from their loose ends in the domain (inside it or on its mirror, not on a fold): each
    unlabelled arc at such an end is read at its middle, and is the line where it reads so; repeated until none is
    added. (Ends where every arc reads a wall or a region are the line's true ends, where it meets other walls.)"""
    at = defaultdict(list)
    for i, sg in enumerate(X["segments"]):
        for v in sg["ends"]:
            at[v].append(i)
    got, seen = Counter(), set()
    for _ in range(rounds):
        deg = defaultdict(Counter)
        for sg in X["segments"]:
            if sg.get("key") is not None:
                for v in sg["ends"]:
                    deg[sg["key"]][v] += 1
        cand = defaultdict(set)
        for k, dv in deg.items():
            for v, c in dv.items():
                p = np.asarray(X["points"][v], float)
                p = p / p.sum()
                if c != 1 or not DOM.inside(p) or min(h(p) for h in DOM.CUTS) < 1e-6:
                    continue                    # (an end on a fold goes on from the turned point: not followed)
                for j in at[v]:
                    if X["segments"][j].get("key") is None and (j, k) not in seen:
                        cand[j].add(k)
                        seen.add((j, k))
        if not cand:
            break
        ids = sorted(cand)
        r = SP.classify([np.asarray(X["segments"][j]["pts"], float)[len(X["segments"][j]["pts"]) // 2] for j in ids],
                        tol=1e-7)
        new = 0
        for j, kk in zip(ids, r):
            if kk in cand[j]:
                X["segments"][j]["key"] = kk
                got[kk] += 1
                new += 1
        if not new:
            break
    print(f"  line arcs followed from loose ends inside the domain: {dict(got)}", flush=True)

def read_labels(X, DOM, group, line_keys):
    """Every arc meeting the domain labelled by its own reading (f4_arcread.py: read once at its middle, an exact point
    of its curve), where there is one: a line where it reads a line, and no line where it reads a wall or region."""
    path = os.path.join(HERE, "exact", f"f4_arcread_{group}.pkl")
    if not os.path.exists(path):
        print("  (no arc readings: f4_arcread.py)", flush=True)
        return set()
    R = pickle.load(open(path, "rb"))
    # (a reading of a shape the map has no wall or region of is a line of its own: a curve where walls cross)
    surf = {F_["key"] for F_ in X["faces"]} | {r for F_ in X["faces"] for r in F_["sides"] if r is not None}
    found = {k for k in R.values() if k is not None and k not in line_keys and k not in surf}
    if found:
        print(f"  lines found by the readings, no shape the map had: {sorted(found)}", flush=True)
    line_keys = set(line_keys) | found
    add, drop = Counter(), Counter()
    for i, k in R.items():
        sg = X["segments"][i]
        if k in line_keys and sg.get("key") != k:
            add[k] += 1
            sg["key"] = k
        elif k not in line_keys and sg.get("key") is not None:
            drop[sg["key"]] += 1
            sg["key"] = None
    print(f"  arcs labelled by their own reading: {dict(add)}; labels the reading drops: {dict(drop)}", flush=True)
    return found


def exact_reader(group, eps=1e-4, ndir=24, dom=None):
    """reader(chart points) -> for each point, the set of region keys read exactly in a small ball about it (the points
    of T: across a mirror the ball's other half is its own mirror image, read on this side). From the chart back to T
    (the chart is a central projection of b), each sample carried into A by the half-turn swap, where the data are."""
    import exactspec
    from a4_dbview import region_lookup
    Mb = np.asarray(exactspec.get(group).M, float)
    C, F = frame(Mb)
    A = np.vstack([F, C])
    L = F4M.RI @ Mb
    look = region_lookup(group)
    D = np.random.default_rng(0).normal(size=(ndir, 4))
    D -= D.mean(1, keepdims=True)
    D /= np.linalg.norm(D, axis=1, keepdims=True)

    def to_b(P):
        y = np.linalg.solve(A, np.vstack([P.T, np.ones(len(P))])).T
        bb = np.linalg.solve(L, y.T).T
        return bb / bb.sum(1, keepdims=True)

    def reader(P, tang=None, nring=72):
        """With tang (the line's direction at each point, in the chart): read on a ring of nring points about the line,
        in the plane across it, so a thin wedge of a region beside the line is not missed."""
        P = np.atleast_2d(np.asarray(P, float))
        b = to_b(P)
        if tang is None:
            Dk = np.broadcast_to(D, (len(P), ndir, 4))
        else:
            t = to_b(P + 1e-4 * np.asarray(tang, float)) - b
            t -= t.mean(1, keepdims=True)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
            # (two directions across the line, in the plane sum = 0 of the tangent space)
            u = np.ones(4) / 2
            basis = []
            for p_, t_ in zip(b, t):
                M = np.vstack([u, t_, np.eye(4)])
                Qm, _ = np.linalg.qr(M.T)
                basis.append(Qm[:, 2:4].T)
            basis = np.array(basis)
            ang = 2 * np.pi * np.arange(nring) / nring
            Dk = np.cos(ang)[None, :, None] * basis[:, None, 0] + np.sin(ang)[None, :, None] * basis[:, None, 1]
        n = Dk.shape[1]
        Q = (b[:, None, :] + eps * Dk).reshape(-1, 4)
        ok = (Q >= 0).all(1)
        if dom is not None:             # (only the part of the ball inside the domain: across a fold lies a turned
            ok &= dom.inside_rows(Q, tol=1e-12)   # copy of some other part of the domain, not this one)
        Q = np.where((Q[:, 1] >= Q[:, 3])[:, None], Q, Q[:, [2, 3, 0, 1]])
        Qc = np.clip(Q, 0, None)
        R = look(Qc / Qc.sum(1, keepdims=True))
        out = [set() for _ in range(len(P))]
        for k, (r, o) in enumerate(zip(R, ok)):
            if o and r is not None:
                out[k // n].add(r)
        return out
    return reader


def split_at_walls(X, SP, line_keys, tol=1e-5):
    """Split every line arc of X where a wall of the map crosses it inside the arc (a crossing the pieces did not keep
    as a point), so each arc runs between points where something meets it and the regions beside it do not change
    along it. The crossing is solved on the arc's chord (bisection on the wall's surface), kept where it lies on a
    wall face of that surface (within tol), and added to X's points."""
    import sympy as sp_
    import exactspec
    from scipy.spatial import cKDTree
    fm = defaultdict(list)
    for F_ in X["faces"]:
        V = np.asarray(F_["mesh"]["verts"], float)
        Fa = np.asarray(F_["mesh"]["faces"], int).reshape(-1, 3)
        if len(Fa):
            fm[F_["surface"]].append((V, Fa, cKDTree(V[Fa].mean(1))))
    fns = {k: sp_.lambdify([exactspec.B], SP.exprs[k], "numpy") for k in fm}
    pts = [np.asarray(p, float) for p in X["points"]]
    new, nsplit = [], 0
    for sg in X["segments"]:
        if sg.get("key") not in line_keys or len(sg["pts"]) < 4:
            new.append(sg)
            continue
        Q = np.asarray(sg["pts"], float)
        cuts = []
        for k, fs in fm.items():
            if k in sg["on"]:
                continue
            w = np.asarray(fns[k](Q.T), float)
            sc = np.abs(w).max()
            if sc < 1e-7:
                continue                    # (the arc lies on this surface)
            for j in range(1, len(w) - 2):
                if not (w[j] * w[j + 1] < 0 and min(abs(w[j - 1]), abs(w[j + 2])) > 1e-4 * sc):
                    continue
                a, b = 0.0, 1.0             # (bisection on the chord Q[j] .. Q[j+1])
                fa = w[j]
                for _ in range(60):
                    m = (a + b) / 2
                    fmv = float(fns[k](Q[j] + m * (Q[j + 1] - Q[j])))
                    if fa * fmv <= 0:
                        b = m
                    else:
                        a, fa = m, fmv
                c = Q[j] + (a + b) / 2 * (Q[j + 1] - Q[j])
                d_ = np.inf
                for V, Fa, tr in fs:
                    _, idx = tr.query(c, k=min(16, len(Fa)))
                    t = Fa[np.atleast_1d(idx)]
                    d_ = min(d_, _pt_tri(np.repeat(c[None], len(t), 0), V[t[:, 0]], V[t[:, 1]], V[t[:, 2]]).min())
                if d_ < tol:
                    cuts.append((j + (a + b) / 2, c, k))
        if not cuts:
            new.append(sg)
            continue
        cuts.sort(key=lambda x: x[0])
        nsplit += 1
        ends, pieces, cur, last = [sg["ends"][0]], [], [Q[0]], 0
        for pos, c, k in cuts:
            j = int(pos)
            cur += list(Q[last + 1:j + 1]) + [c]
            pieces.append(cur)
            pts.append(c)
            ends.append(len(pts) - 1)
            cur, last = [c], j
        cur += list(Q[last + 1:])
        pieces.append(cur)
        ends.append(sg["ends"][1])
        for n_, pc in enumerate(pieces):
            if len(pc) >= 2:
                new.append({**sg, "pts": [list(p) for p in pc], "ends": (ends[n_], ends[n_ + 1]),
                            "split_from": sg.get("split_from", id(sg))})
    X["segments"] = new
    X["points"] = pts
    return nsplit


def axes_off_lines(axes, lines, near=2e-4, n=600):
    """The half-turns' axes drawn only where no line of the map lies along them (a dashed axis over a line hides
    stretches of it): each axis cut into the runs no line covers."""
    from scipy.spatial import cKDTree
    LP = []
    for ln in lines:
        P = np.asarray(ln["pts"], float)
        for a, b in zip(P[:-1], P[1:]):
            k = max(1, int(np.ceil(np.linalg.norm(b - a) / (near / 2))))
            LP += list(a + np.outer(np.arange(k + 1) / k, b - a))
    if not LP:
        return axes
    tree = cKDTree(np.array(LP))
    out = []
    for ax in axes:
        A, B = (np.asarray(p, float) for p in (ax["pts"][0], ax["pts"][-1]))
        P = A + np.outer(np.linspace(0, 1, n), B - A)
        free = tree.query(P)[0] > near
        run = []
        for p, f in zip(list(P) + [None], list(free) + [False]):
            if f:
                run.append(p)
                continue
            if len(run) >= 2:
                out.append({"pts": [list(np.round(run[0], 5)), list(np.round(run[-1], 5))], "name": ax["name"]})
            run = []
    return out


def dom_chart_planes(DOM, chart):
    """The domain's faces as planes of the chart: [(point, unit normal)]."""
    Cc = np.array([chart(np.asarray(c, float)) for c in DOM.CORNERS], float)
    out = []
    for _, _, lp in DOM.FACES:
        a, b, c = Cc[list(lp)]
        n = np.cross(b - a, c - a)
        out.append((a, n / np.linalg.norm(n)))
    return out


def piece_stops(lines, planes, axes, tol=2e-5):
    """The points (rounded chart points) where a line's pieces end: where any number of arcs but two meet (another
    line, a branch, an end, where it meets a face of the domain), or where it crosses a half-turn's axis (the two sides
    are copies of each other). A line running along a face or an axis is not cut along it."""
    ends = defaultdict(list)            # ((line, point) -> the next point along each of the line's arcs from it)
    for ln in lines:
        P = ln["pts"]
        if len(P) > 1:
            ends[(ln["id"], tuple(np.round(P[0], 5)))].append(np.asarray(P[1], float))
            ends[(ln["id"], tuple(np.round(P[-1], 5)))].append(np.asarray(P[-2], float))
    stops = set()
    for (lid, p), nxt in ends.items():
        if len(nxt) != 2:
            stops.add((lid, p))         # (an end of the curve, or a branch of it; another line crossing it is not)
            continue
        q = np.asarray(p, float)
        for A, B in axes:
            u = (B - A) / np.linalg.norm(B - A)

            def off(x):
                r = x - A
                return np.linalg.norm(r - (r @ u) * u)
            if off(q) < tol and not all(off(x) < 1e-4 for x in nxt):
                stops.add((lid, p))     # (it crosses the axis here, not along it)
                break
    return stops

def fill_bounds(d, near=1e-4):
    """Each shape's boundary, from the map's own drawing (as a4_map gives the A4 maps theirs): a region's, the walls of
    its shell, the named lines its outline runs along and the points on its boundary; a wall's, the named lines its
    outline runs along and the points on it; a line's, the points on it; a point has none. Then each wall's and line's
    "separates": the shapes one degree up whose boundary it is."""
    from scipy.spatial import cKDTree
    walls, lines_ = d["walls"], d["lines"]
    dim = {t["id"]: t["dim"] for t in d["types"]}
    pts = [(p["id"], np.asarray(p["q"], float)) for p in d.get("points", [])]
    by_wall = defaultdict(lambda: [[], []])
    for w in walls:
        V = np.asarray(w["verts"], float).reshape(-1, 3)
        F = np.asarray(w["faces"], int).reshape(-1, 3)
        m = by_wall[w["id"]]
        o = sum(len(v) for v in m[0])
        m[0].append(V)
        m[1].append(F + o)
    by_line = defaultdict(list)
    for ln in lines_:
        P = np.asarray(ln["pts"], float)
        for a, b in zip(P[:-1], P[1:]):
            k = max(1, int(np.ceil(np.linalg.norm(b - a) / (near / 2))))
            by_line[ln["id"]] += list(a + np.outer(np.arange(k + 1) / k, b - a))
    line_tree = {k: cKDTree(np.array(v)) for k, v in by_line.items() if v}

    def pts_near_mesh(V, F):
        if not pts or not len(F):
            return set()
        Q = np.array([q for _, q in pts])
        dd = shell_dist(V, F, Q)
        return {pid for (pid, _), x in zip(pts, dd) if x < near}

    def outline_lines(i):
        out = set()
        for sgm in d.get("outlines", {}).get(i, []):
            if sgm.get("line"):
                out.add(sgm["line"])
        return out
    bounds = {t["id"]: set() for t in d["types"]}
    for t in d["types"]:
        i = t["id"]
        if t["dim"] == "line" and i in line_tree:
            bounds[i] |= {pid for pid, q in pts if line_tree[i].query(q)[0] < near}
        elif t["dim"] == "wall" and by_wall[i][0]:
            V, F = np.vstack(by_wall[i][0]), np.vstack(by_wall[i][1])
            bounds[i] |= outline_lines(i) | pts_near_mesh(V, F)
        elif t["dim"] == "region" and i in d.get("shells", {}):
            sh = d["shells"][i]
            ws = sorted({walls[wi]["id"] for wi in sh["walls"]})
            bounds[i] |= set(ws) | outline_lines(i)
            Vs = [np.asarray(walls[wi]["verts"], float).reshape(-1, 3) for wi in sh["walls"]]
            Fs, o = [], 0
            for wi, V in zip(sh["walls"], Vs):
                Fs.append(np.asarray(walls[wi]["faces"], int).reshape(-1, 3) + o)
                o += len(V)
            if Vs:
                bounds[i] |= pts_near_mesh(np.vstack(Vs), np.vstack(Fs))
    order_ = {"region": 0, "wall": 1, "line": 2, "point": 3}
    for t in d["types"]:
        t["bounds"] = sorted((b for b in bounds[t["id"]] if b in dim and b != t["id"]),
                             key=lambda b: (order_[dim[b]], b))
    up = {"point": "line", "line": "wall", "wall": "region"}
    sep = defaultdict(set)
    for t in d["types"]:
        for b in t["bounds"]:
            if up.get(dim[b]) == t["dim"]:
                sep[b].add(t["id"])
    for t in d["types"]:
        if t["dim"] in ("wall", "line") and (sep[t["id"]] or not t.get("separates")):
            t["separates"] = sorted(sep[t["id"]] | set(t.get("separates") or []))
    return d



def wall_seeds(walls, wallT, key_of, src=None, join=2e-5, seam=1e-5, folds=()):
    """A point in the middle of each piece of each wall as drawn: the wall's drawn pieces joined where they touch
    (the exact parts it is drawn from meet along curves), and in each the drawn point farthest from the piece's edge
    (its seams left out), given in T coordinates (exact, so it reads its wall). -> [(key, point)]."""
    from scipy.spatial import cKDTree
    out = []
    # (a piece: what shows as one contiguous sheet: the wall's drawn parts joined where they share a stretch of edge
    #  (the wall going on across another wall it meets is one piece), not where they only touch at a point; a wall's
    #  copies lying in a fold of the domain (its mirror copies there, across the half-turn's axis in the fold) are kept
    #  apart; copies lying in a mirror of the domain are more of the same sheet, the mirror fixing it)
    by = defaultdict(list)
    for wi, w in enumerate(walls):
        if wi in wallT and w["faces"]:
            cp = (src or {}).get(wi)
            by[(w["id"], None if cp is None or cp[1] is None or cp[1][1] not in folds else cp[1])].append(wi)
    for (wid, _), wis in by.items():
        Vs = [np.asarray(walls[wi]["verts"], float).reshape(-1, 3) for wi in wis]
        Fs = [np.asarray(walls[wi]["faces"], int).reshape(-1, 3) for wi in wis]
        allV = np.vstack(Vs)
        owner = np.concatenate([np.full(len(V), k) for k, V in enumerate(Vs)])
        par = list(range(len(wis)))

        def rt(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        shared = defaultdict(list)
        for a, b in cKDTree(allV).query_pairs(join):
            if owner[a] != owner[b]:
                shared[tuple(sorted((owner[a], owner[b])))].append(allV[a])
        for (ka, kb), P in shared.items():
            P = np.asarray(P)
            if len(P) >= 2 and np.linalg.norm(P.max(0) - P.min(0)) > 1e-3:
                par[rt(ka)] = rt(kb)            # (a shared stretch of edge, not a point)
        comps = defaultdict(list)
        for k in range(len(wis)):
            comps[rt(k)].append(k)
        for ks in comps.values():
            V = np.vstack([Vs[k] for k in ks])
            T_ = np.vstack([wallT[wis[k]] for k in ks])
            F, o = [], 0
            for k in ks:
                F.append(Fs[k] + o)
                o += len(Vs[k])
            F = np.vstack(F)
            ar = (np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2).sum()
            if ar < 1e-5:
                continue                # (a piece too small to mark)
            # (each piece's own edge, less the seams where it meets another piece of this one)
            rim = []
            for k in ks:
                cnt = Counter()
                for f in Fs[k]:
                    for i in range(3):
                        cnt[tuple(sorted((int(f[i]), int(f[(i + 1) % 3]))))] += 1
                E = [e for e, c in cnt.items() if c == 1]
                if not E:
                    continue
                mids = np.array([(Vs[k][a] + Vs[k][b]) / 2 for a, b in E])
                on_other = np.zeros(len(E), bool)
                for j in ks:
                    if j != k:
                        on_other |= shell_dist(Vs[j], Fs[j], mids) < seam
                for (a, b), x in zip(E, on_other):
                    if not x:
                        rim += [Vs[k][a] + (Vs[k][b] - Vs[k][a]) * t for t in np.linspace(0, 1, 5)]
            if not rim:
                continue
            d, _ = cKDTree(np.array(rim)).query(V)
            out.append((key_of[wid], T_[int(np.argmax(d))]))
    return out


def join_runs(runs, tol=1e-5, stop=()):
    """Polylines {"line", "pts"} of the same line joined where an end of one meets an end of another (never at a point
    of stop: rounded chart points where pieces end)."""
    out = []
    by = defaultdict(list)
    for r in runs:
        by[r["line"]].append([list(p) for p in r["pts"]])
    for lid, ps in by.items():
        ps = [p for p in ps if len(p) >= 2]
        changed = True
        while changed:
            changed = False
            for i in range(len(ps)):
                for j in range(len(ps)):
                    if i == j or ps[i] is None or ps[j] is None:
                        continue
                    a, b = ps[i], ps[j]
                    near = lambda u, v: (np.linalg.norm(np.subtract(u, v)) < tol   # noqa: E731
                                         and (lid, tuple(np.round(u, 5))) not in stop)
                    if near(a[-1], b[0]):
                        ps[i] = a + b[1:]
                    elif near(a[-1], b[-1]):
                        ps[i] = a + b[::-1][1:]
                    elif near(a[0], b[-1]):
                        ps[i] = b + a[1:]
                    elif near(a[0], b[0]):
                        ps[i] = b[::-1] + a[1:]
                    else:
                        continue
                    ps[j] = None
                    changed = True
            ps = [p for p in ps if p is not None]
        out += [{"line": lid, "pts": p} for p in ps]
    return out


def _pt_tri(p, A, B, C):
    """Distance from each point p[i] to triangle (A[i], B[i], C[i])."""
    ab, ac = B - A, C - A
    d1, d2 = (ab * (p - A)).sum(1), (ac * (p - A)).sum(1)
    d3, d4 = (ab * (p - B)).sum(1), (ac * (p - B)).sum(1)
    d5, d6 = (ab * (p - C)).sum(1), (ac * (p - C)).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den[den == 0] = 1e-30
    q = A + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    out = (va < 0) | (vb < 0) | (vc < 0)
    if out.any():
        def seg(P, X, Y):
            t = np.clip(((P - X) * (Y - X)).sum(1) / np.maximum(((Y - X) ** 2).sum(1), 1e-30), 0, 1)
            return X + (Y - X) * t[:, None]
        po = p[out]
        cs = np.stack([seg(po, A[out], B[out]), seg(po, B[out], C[out]), seg(po, C[out], A[out])])
        k = np.linalg.norm(cs - po, axis=2).argmin(0)
        q[out] = cs[k, np.arange(len(po))]
    return np.linalg.norm(q - p, axis=1)


def shell_dist(V, F, P, k=24):
    """Distance from points P to the mesh (V, F), over the k triangles with the nearest centres."""
    from scipy.spatial import cKDTree
    _, idx = cKDTree(V[F].mean(1)).query(P, k=min(k, len(F)))
    idx = idx.reshape(len(P), -1)
    best = np.full(len(P), np.inf)
    for j in range(idx.shape[1]):
        t = F[idx[:, j]]
        best = np.minimum(best, _pt_tri(P, V[t[:, 0]], V[t[:, 1]], V[t[:, 2]]))
    return best


def shells_outlines(d, near=3e-4, touch=1e-3, min_run=6e-3, reader=None):
    """Each wall's and region's outline, from the map's own drawing (chart coordinates): a wall's, the edge of all its
    drawn surface; a region's, the curves where its boundary turns from one wall to another (an edge two of its
    boundary's wall pieces of different walls share) or where one of its walls meets a face of the domain. Each
    curve named for the line it runs along (within near of the line's drawn points), else drawn as walls meeting;
    the domain's own edges are left to the frame."""
    from scipy.spatial import cKDTree
    V0 = np.array(d["domain"]["verts"], float)
    planes, folds = [], set()
    for fc in d["domain"]["faces"]:
        if fc.get("kind") == "fold" or str(fc.get("name", "")).startswith("the fold"):
            folds.add(len(planes))
        a, b, c = V0[fc["loop"]]
        n = np.cross(b - a, c - a)
        planes.append((a, n / np.linalg.norm(n)))
    LP, LI = [], []
    for ln in d["lines"]:
        P = np.asarray(ln["pts"], float)
        for a, b in zip(P[:-1], P[1:]):
            k = max(1, int(np.ceil(np.linalg.norm(b - a) / (near / 2))))
            LP += [a + (b - a) * t for t in np.arange(k + 1) / k]
            LI += [ln["id"]] * (k + 1)
    tree = cKDTree(np.array(LP)) if LP else None

    def on_planes(p):
        return [i for i, (a, n) in enumerate(planes) if abs((p - a) @ n) < 2e-4]

    def piece_edges(V, F):
        """The boundary edges of one mesh (used by one triangle), as pairs of rounded points."""
        cnt = Counter()
        for f in F:
            for i in range(3):
                e = tuple(sorted((tuple(np.round(V[f[i]], 5)), tuple(np.round(V[f[(i + 1) % 3]], 5)))))
                if e[0] != e[1]:
                    cnt[e] += 1
        return [e for e, c in cnt.items() if c == 1]

    def label(e):
        m = (np.asarray(e[0]) + np.asarray(e[1])) / 2
        if tree is None:
            return ""
        dd, i = tree.query(m)
        if dd > near:
            return ""
        d0, i0 = tree.query(e[0])
        d1, i1 = tree.query(e[1])
        return LI[i] if (d0 < near and d1 < near) else ""

    def chain(edges):
        """Edges -> polylines (joined where they meet end to end, by label)."""
        out = []
        by = defaultdict(list)
        for e, lab in edges:
            by[lab].append(e)
        for lab, es in by.items():
            adj = defaultdict(list)
            for k, (a, b) in enumerate(es):
                adj[a].append((k, b))
                adj[b].append((k, a))
            used = set()
            for k, (a, b) in enumerate(es):
                if k in used:
                    continue
                used.add(k)
                path = [a, b]
                for end in (0, 1):
                    while True:
                        tip = path[-1] if end == 0 else path[0]
                        nxt = [(j, q) for j, q in adj[tip] if j not in used]
                        if len(nxt) != 1 or len(adj[tip]) != 2:
                            break
                        j, q = nxt[0]
                        used.add(j)
                        if end == 0:
                            path.append(q)
                        else:
                            path.insert(0, q)
                out.append({"line": lab, "pts": [list(p) for p in path]})
        return out

    walls = d["walls"]
    pe = [piece_edges(np.asarray(w["verts"], float), w["faces"]) if w["faces"] else [] for w in walls]
    ol = {}
    # (a wall: the edges of its drawn surface, pieces taken together)
    by_wall = defaultdict(Counter)
    origin = defaultdict(dict)          # (wall id -> edge -> the piece it came from)
    pieces_of = defaultdict(list)       # (wall id -> [(index in walls, verts, faces)])
    for wi, w in enumerate(walls):
        V = np.asarray(w["verts"], float)
        if w["faces"]:
            pieces_of[w["id"]].append((wi, V.reshape(-1, 3), np.asarray(w["faces"], int).reshape(-1, 3)))
        for f in w["faces"]:
            for i in range(3):
                e = tuple(sorted((tuple(np.round(V[f[i]], 5)), tuple(np.round(V[f[(i + 1) % 3]], 5)))))
                if e[0] != e[1]:
                    by_wall[w["id"]][e] += 1
                    origin[w["id"]][e] = wi
    # (a wall: the edge of its drawn surface; where it runs into a face of the domain it goes on past it (turned at a
    #  fold, mirrored at a mirror), so that is no edge of it, unless the wall lies in that face)
    in_face = defaultdict(set)
    face_area = defaultdict(float)      # (a wall lies in a face where a real area of it does, not a sliver along an edge)
    for w in walls:
        V = np.asarray(w["verts"], float).reshape(-1, 3)
        for f in w["faces"]:
            for i, (a_, n_) in enumerate(planes):
                if all(abs((V[q] - a_) @ n_) < 2e-4 for q in f):
                    face_area[(w["id"], i)] += np.linalg.norm(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])) / 2
    for (wid_, i), ar in face_area.items():
        if ar > 1e-4:
            in_face[wid_].add(i)
    for wid, cnt in by_wall.items():
        es = []
        for e, c in cnt.items():
            if c != 1:
                continue
            common = set(on_planes(np.asarray(e[0]))) & set(on_planes(np.asarray(e[1])))
            if common - in_face[wid]:
                continue
            es.append(e)
        # (a seam between two pieces of the wall, the exact parts it is drawn from, is inside it, not an edge of it:
        #  an edge whose middle lies on another piece of the same wall is left out)
        if len(pieces_of[wid]) > 1 and es:
            mids = np.array([(np.asarray(a) + np.asarray(b)) / 2 for a, b in es])
            src = np.array([origin[wid][e] for e in es])
            inside = np.zeros(len(es), bool)
            for wi, V, F in pieces_of[wid]:
                other = src != wi
                if other.any():
                    inside[other] |= shell_dist(V, F, mids[other]) < 1e-5
            es = [e for e, x in zip(es, inside) if not x]
        ol[wid] = chain([(e, label(e)) for e in es])
        # (and every named line lying on the wall, inside it as well as on its edge: where the wall goes on across a
        #  line as its own copy (sigwosbitic across sebtic, the swap's axis), the line is still an edge of each copy)
        if pieces_of[wid]:
            WV = np.vstack([V for _, V, _ in pieces_of[wid]])
            WF, o_ = [], 0
            for _, V, F in pieces_of[wid]:
                WF.append(F + o_)
                o_ += len(V)
            WF = np.vstack(WF)
            for li, ln in enumerate(d["lines"]):
                P = np.asarray(ln["pts"], float)
                if len(P) < 2 or np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 1e-4:
                    continue            # (an arc of no length: a point, no edge)
                Q = P[np.linspace(0, len(P) - 1, 5).astype(int)]
                if np.median(shell_dist(WV, WF, Q)) < 1e-4:
                    ol[wid].append({"line": ln["id"], "arc": li})
    # (a region: every named line along which the region itself is met, read exactly in a small ball about each point
    #  of the line (reader), drawn as far as it is met there; else, from the drawing, how far the line lies on the
    #  region's drawn boundary. Plus, dashed, where two different walls of its boundary meet with no named line there.
    #  Faces of the domain are never edges of a region: it goes on past them)
    lineQ = []
    for ln in d["lines"]:
        P = np.asarray(ln["pts"], float)
        if len(P) < 2:
            lineQ.append(None)
            continue
        Q = [P[0]]
        for a_, b_ in zip(P[:-1], P[1:]):
            k = max(1, int(np.ceil(np.linalg.norm(b_ - a_) / 2e-3)))
            Q += [a_ + (b_ - a_) * t for t in np.arange(1, k + 1) / k]
        lineQ.append(np.array(Q))
    # (which regions each arc borders: the arcs are the exact map's, between their known ends, and the regions beside
    #  an arc do not change along it; read across it at five points inside it, the region taken where most read it)
    beside = None
    if reader is not None:
        Qs, Ts, idx = [], [], []
        for li, ln in enumerate(d["lines"]):
            P = np.asarray(ln["pts"], float)
            if len(P) < 2:
                continue
            cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            if cum[-1] < 1e-6:
                continue
            for t in cum[-1] * np.array([.1, .3, .5, .7, .9]):
                j = min(max(int(np.searchsorted(cum, t)), 1), len(P) - 1)
                u = (t - cum[j - 1]) / max(cum[j] - cum[j - 1], 1e-30)
                Qs.append(P[j - 1] + (P[j] - P[j - 1]) * u)
                Ts.append(P[j] - P[j - 1])
                idx.append(li)
        rs = reader(np.array(Qs), np.array(Ts), nring=360)
        key_id = {t["key"]: t["id"] for t in d["types"]}
        cnt = defaultdict(Counter)
        for li, r in zip(idx, rs):
            for k in r:
                cnt[li][key_id.get(k, k)] += 1
        beside = {li: {r for r, c in cc.items() if c >= 3} for li, cc in cnt.items()}
    for rid, sh in d["shells"].items():
        out = []
        if beside is not None:
            for li, ln in enumerate(d["lines"]):
                if rid in beside.get(li, ()):
                    out.append({"line": ln["id"], "arc": li})   # (the whole arc: drawn from d["lines"][li])
        else:
            SV, SF = [np.asarray(sh["verts"], float).reshape(-1, 3)], [np.asarray(sh["faces"], int).reshape(-1, 3)]
            o = len(SV[0])
            for wi in sh["walls"]:
                w = walls[wi]
                SV.append(np.asarray(w["verts"], float).reshape(-1, 3))
                SF.append(np.asarray(w["faces"], int).reshape(-1, 3) + o)
                o += len(SV[-1])
            SV, SF = np.vstack(SV), np.vstack(SF)
            for ln, Q in zip(d["lines"], lineQ):
                if Q is None or not len(SF):
                    continue
                on = shell_dist(SV, SF, Q) < touch
                run = []
                for q, ok in zip(list(Q) + [None], list(on) + [False]):
                    if ok:
                        run.append(q)
                        continue
                    if len(run) >= 2:
                        out.append({"line": ln["id"], "pts": [list(np.round(p, 6)) for p in run]})
                    run = []
            out = [r for r in join_runs(out) if np.linalg.norm(np.diff(r["pts"], axis=0), axis=1).sum() > min_run]
        own = defaultdict(set)
        for wi in sh["walls"]:
            for e in pe[wi]:
                own[e].add(walls[wi]["id"])
        es = []
        for e, ws in own.items():
            if len(ws) >= 2 and not label(e):
                es.append((e, ""))
        ol[rid] = out + chain(es)
    return ol


if __name__ == "__main__":
    for g in sys.argv[1:] or ["kicontic", "iocontic"]:
        build(g)
