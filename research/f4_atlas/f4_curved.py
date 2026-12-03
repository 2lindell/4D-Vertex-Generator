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

    def line_in(Q):
        """A polyline (T coordinates) cut to the domain: its runs, in the chart."""
        Q = Q[:: max(1, len(Q) // 40)] + [Q[-1]]
        runs = DOM.clip_line(Q) if DOM else [Q]
        return [chartv(r) for r in runs if len(r) > 1]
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
            Vt, Ft = DOM.clip_mesh(F_["mesh"]["verts"], [list(map(int, t_)) for t_ in F_["mesh"]["faces"]])
            if not Ft:
                continue
            groups = defaultdict(list)
            for f_, sd in zip(Ft, triangle_sides(Vt, Ft, LOOK, DOM, *surf_fns(F_["surface"]))):
                groups[sd].append(f_)
            for sd, fs in groups.items():
                used = sorted({v for f_ in fs for v in f_})
                re_ = {v: i for i, v in enumerate(used)}
                walls.append({"id": t["id"], "verts": chartv([Vt[v] for v in used]),
                              "faces": [[re_[v] for v in f_] for f_ in fs]})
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
        if on_face and F_["sides"][0] in T and T[F_["sides"][0]]["dim"] == "region":
            shells_tri[F_["sides"][0]].append(mesh)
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
            if sf is None:                  # (a fold is no edge of a region: it goes on past it, turned; left unfilled)
                continue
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
    lines, edges, runs = [], [], defaultdict(dict)
    for sg in X["segments"]:
        Q = [np.asarray(q, float) for q in sg["pts"]]
        if np.linalg.norm(np.diff(np.array(Q), axis=0), axis=1).sum() < 1e-5:
            continue
        rr = line_in(Q)
        if not rr:
            continue
        pts = rr[0]
        t = T.get(sg["key"])
        if t is not None and t["dim"] == "line":
            for pts_ in rr:
                lines.append({"id": t["id"], "pts": pts_})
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
        cand = [(Tk[k], tuple(y)) for k, y in centres(group, X, {k for k, t in Tk.items() if t["dim"] == "line"}, DOM)
                if k in Tk and Tk[k]["dim"] != "line"]
        # (a line's marker: the middle of one of its arcs whose own reading (f4_arcread.py) is the line, the one
        #  farthest from the folds, so the seed there makes the line itself)
        rp = os.path.join(HERE, "exact", f"f4_arcread_{group}.pkl")
        RD = pickle.load(open(rp, "rb")) if os.path.exists(rp) else {}
        best = {}
        for i, kk in RD.items():
            if kk in Tk and Tk[kk]["dim"] == "line":
                Q = np.asarray(X["segments"][i]["pts"], float)
                y0 = Q[len(Q) // 2] / Q[len(Q) // 2].sum()
                for g in DOM.GENS:          # (the arc where the data are, or its image in the domain)
                    y = y0[g]
                    if DOM.inside(y) and (len(DOM.GENS) == 1 or y0[1] - y0[3] >= -1e-12):
                        dep = min(h(y) for h in DOM.CUTS)
                        if dep > best.get(kk, (-1, None))[0]:
                            best[kk] = (dep, y)
        cand += [(Tk[kk], tuple(y)) for kk, (_, y) in best.items()]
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
    out = {"group": group, "order": order, "domain": dom, "types": types, "walls": walls, "lines": lines,
           "edges": edges, "points": points, "examples": examples, "shells": shells, "exact": True,
           "unlisted": sum(unl.values())}
    if DOM:                             # (the half-turns' axes: from the centre across the fold each turns)
        out["axes"] = [{"pts": [r5(chart(DOM.CORNERS[3])), r5(chart(np.asarray(a, float)))], "name": nm_}
                       for a, nm_ in DOM.AXES]
        out["inner"] = [{"pts": [r5(chart(np.asarray(q, float))) for q in (a, b, c, a)], "name": nm_}
                        for a, b, c, nm_ in getattr(DOM, "INNER", [])]
    # the outlines of the walls and regions, from the exact arcs (the seed solve's pieces and cells): a wall's, the
    # arcs bounding its pieces (one shared by two of its own pieces, where another wall crosses it, is inside it); a
    # region's, the arcs where its shell turns from one surface, or one wall, to another. Each arc named by the line
    # the seed solve grew along it, else drawn as walls meeting. The chamber's own edges are left to the frame.
    ssp = DP(f"a4_seedsolve_{group}.pkl")
    if os.path.exists(ssp):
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
        out["outlines"] = shells_outlines(out)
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


def shells_outlines(d, near=3e-4, touch=1e-3, min_run=4e-3):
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
    for wi, w in enumerate(walls):
        V = np.asarray(w["verts"], float)
        for f in w["faces"]:
            for i in range(3):
                e = tuple(sorted((tuple(np.round(V[f[i]], 5)), tuple(np.round(V[f[(i + 1) % 3]], 5)))))
                if e[0] != e[1]:
                    by_wall[w["id"]][e] += 1
    in_fold = set()
    for w in walls:
        V = np.asarray(w["verts"], float).reshape(-1, 3)
        for f in w["faces"]:
            if any(all(abs((V[q] - planes[i][0]) @ planes[i][1]) < 2e-4 for q in f) for i in folds):
                in_fold.add(w["id"])
                break
    for wid, cnt in by_wall.items():
        es = [e for e, c in cnt.items() if c == 1]
        es = [e for e in es if len(set(on_planes(np.asarray(e[0]))) & set(on_planes(np.asarray(e[1])))) < 2]
        if wid not in in_fold:
            es = [e for e in es if not (set(on_planes(np.asarray(e[0]))) & set(on_planes(np.asarray(e[1]))) & folds)]
        #   (a wall that runs into a fold goes on past it, turned: its edge there is no edge of it; a wall lying in
        #    the fold keeps its edges)
        ol[wid] = chain([(e, label(e)) for e in es])
    # (a region: every named line that lies on its boundary, drawn as far as it lies there, read from the line's own
    #  drawn points against the region's drawn boundary; plus, dashed, where its boundary turns from one wall to
    #  another with no named line there)
    for rid, sh in d["shells"].items():
        SV, SF = [np.asarray(sh["verts"], float).reshape(-1, 3)], [np.asarray(sh["faces"], int).reshape(-1, 3)]
        o = len(SV[0])
        for wi in sh["walls"]:
            w = walls[wi]
            SV.append(np.asarray(w["verts"], float).reshape(-1, 3))
            SF.append(np.asarray(w["faces"], int).reshape(-1, 3) + o)
            o += len(SV[-1])
        SV, SF = np.vstack(SV), np.vstack(SF)
        out = []
        if len(SF):
            for ln in d["lines"]:
                P = np.asarray(ln["pts"], float)
                if len(P) < 2:
                    continue
                Q = [P[0]]
                for a, b in zip(P[:-1], P[1:]):
                    k = max(1, int(np.ceil(np.linalg.norm(b - a) / 2e-3)))
                    Q += [a + (b - a) * t for t in np.arange(1, k + 1) / k]
                Q = np.array(Q)
                on = shell_dist(SV, SF, Q) < touch
                run = []
                for q, ok in zip(list(Q) + [None], list(on) + [False]):
                    if ok:
                        run.append(q)
                        continue
                    if len(run) >= 2 and np.linalg.norm(np.diff(run, axis=0), axis=1).sum() > min_run:
                        out.append({"line": ln["id"], "pts": [list(np.round(p, 6)) for p in run]})
                    run = []
        own = defaultdict(set)
        for wi in sh["walls"]:
            for e in pe[wi]:
                own[e].add(walls[wi]["id"])
        es = []
        for e, ws in own.items():
            pa, pb = np.asarray(e[0]), np.asarray(e[1])
            common = set(on_planes(pa)) & set(on_planes(pb))
            if len(common) >= 2:
                continue                # (the domain's own edge)
            if common & folds and len(ws) < 2:
                continue                # (a wall running into a fold: the region goes on past it, turned)
            if (len(ws) >= 2 or common) and not label(e):
                es.append((e, ""))
        ol[rid] = out + chain(es)
    return ol

if __name__ == "__main__":
    for g in sys.argv[1:] or ["kicontic", "iocontic"]:
        build(g)
