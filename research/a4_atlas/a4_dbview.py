"""The seed solve's shapes narrowed to the closed database's domain (f4_atlas/f4_atlasdb.py), where there is one: the
wall pieces are its faces (a wall between two region volumes), the regions' sides and shells only the faces beside its
chosen volumes, the lines and points only those on such faces. So the map drawn is the database's: each region volume
once, whole.

    SS = narrow(group, SS, X)      # (a4_exactpieces, f4_curved)
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from datapath import DP


def narrow(group, SS, X):
    path = DP(f"a4_atlasdb_{group}.pkl")
    if SS is None or not os.path.exists(path):
        return SS
    DB = pickle.load(open(path, "rb"))
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    faces = X["faces"]
    chosen = set(DB["chosen"])
    vol, side_piece = SM["volume"], SM["side_piece"]
    key_of_name = {v: k for k, v in SM["names"].items()}

    def beside(fi):
        return any(side_piece.get((fi, sd)) is not None and vol[side_piece[(fi, sd)]] in chosen for sd in (0, 1))
    mine = {fi for fi, _ in side_piece if beside(fi)}
    pieces = []
    for r in DB["faces"]:
        fs = r["faces"]
        cnt = {}
        for fi in fs:
            for i, _ in faces[fi]["cycle"]:
                cnt[i] = cnt.get(i, 0) + 1
        edges = [(i, fw) for fi in fs for i, fw in faces[fi]["cycle"] if cnt[i] % 2]
        deep = SM["points"].get(max(fs, key=lambda f: len(faces[f]["cycle"])))
        pieces.append({"surface": r["surface"], "faces": sorted(fs), "edges": edges, "deep": np.asarray(deep, float),
                       "depth": 0.0, "key": key_of_name.get(r["wall"], r["wall"]), "inserted": False, "wall": True})
    wall = {fi: k for fi, k in SM["wall"].items() if fi in mine}
    arcs = {i for fi in mine for i, _ in faces[fi]["cycle"]}
    pts = {v for i in arcs for v in X["segments"][i]["ends"]}
    out = dict(SS)
    out.update(pieces=pieces, wall=wall,
               side_key={fi: k for fi, k in SM["side_key"].items() if fi in mine},
               seg_key={i: k for i, k in SS["seg_key"].items() if i in arcs},
               pt_key={v: k for v, k in SS["pt_key"].items() if v in pts},
               names=SM["names"])
    return out


class Domain:
    """Oxitic's shape domain, the tetrahedron D = T n {b4 <= b1, b2, b3} (corners e1, e2, e3 and T's centre). The map has
    three half-turns through the centre that keep every shape: the swap b1 <-> b3, b2 <-> b4 (about sebtic), r1 r4
    b1 <-> b2, b3 <-> b4 (about bimtec's line) and their product b1 <-> b4, b2 <-> b3; they carry D onto the other three
    such cones of T, and each folds one side face of D onto itself, about its axis (from the centre to the middle of
    the opposite edge). D lies in A = T n {b2 >= b4}, where the map's sign pieces are read."""

    CORNERS = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.25, 0.25, 0.25, 0.25]], float)
    LABELS = ["e1", "e2", "e3", "centre"]
    # (each face: the surface it lies on (None: a fold, not a mirror), its name, its corners)
    FACES = [(None, "the fold b1 = b4 (half-turn b1 \u2194 b4, b2 \u2194 b3 about the centre \u2013 (e2 + e3) / 2)", (1, 2, 3)),
             (None, "the fold b2 = b4 (the swap b1 \u2194 b3, b2 \u2194 b4 about sebtic, the centre \u2013 (e1 + e3) / 2)", (0, 2, 3)),
             (None, "the fold b3 = b4 (half-turn b1 \u2194 b2, b3 \u2194 b4 about bimtec, the centre \u2013 (e1 + e2) / 2)", (0, 1, 3)),
             (3, "the mirror \u03b23 + \u03b24 = 0", (0, 1, 2))]
    AXES = [((0, 0.5, 0.5, 0), "the half-turn b1 \u2194 b4, b2 \u2194 b3"), ((0.5, 0, 0.5, 0), "the swap (sebtic)"),
            ((0.5, 0.5, 0, 0), "the half-turn r1 r4 (bimtec)")]
    V4 = [[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0]]
    CUT_VECS = [(1, 0, 0, -1), (0, 1, 0, -1), (0, 0, 1, -1)]
    CUTS = [lambda v: float(v[0] - v[3]), lambda v: float(v[1] - v[3]), lambda v: float(v[2] - v[3])]

    def __init__(self, group):
        import exactspec
        self.SP = SP = exactspec.get(group)
        self.Mb = np.asarray(SP.M, float)
        self.Bm = np.linalg.inv(self.Mb)
        self.G = np.asarray(pickle.load(open(DP(f"a4_sphere_{group}.pkl"), "rb"))["elements"], float)

    @classmethod
    def inside(cls, y, tol=1e-9):
        y = np.asarray(y, float)
        return y.min() >= -tol and all(float(np.dot(c, y)) >= -tol for c in cls.CUT_VECS)

    @classmethod
    def inside_rows(cls, Q, tol=1e-12):
        Q = np.asarray(Q, float)
        return (Q.min(1) >= -tol) & ((Q @ np.asarray(cls.CUT_VECS, float).T).min(1) >= -tol)

    @classmethod
    def into(cls, y):
        """A point of T carried into D by the half-turn that makes b4 its smallest coordinate."""
        y = np.asarray(y, float)
        return y[cls.V4[int(np.argmin([y[p[3]] for p in cls.V4]))]]

    # (the map's data are read in A = T n {b2 >= b4}; a domain is the union of the images y[g] of parts of A, for g in
    #  GENS, permutations of T's coordinates that keep every shape)
    A_CUT = (0, 1, 0, -1)
    GENS = [[0, 1, 2, 3]]

    @classmethod
    def _cuts_for(cls, g):
        """The cuts, on a point y of A, that put its image y[g] in the domain (and y in A)."""
        out = [np.asarray(cls.A_CUT, float)]
        for c in cls.CUT_VECS:
            v = np.zeros(4)
            for i in range(4):
                v[g[i]] += c[i]
            out.append(v)
        return out

    def clip_mesh(self, V, F):
        """A mesh of A (T coordinates) cut to the domain, every image together."""
        outV, outF = [], []
        for g in self.GENS:
            Vg, Fg = V, F
            for c in self._cuts_for(g):
                if not Fg:
                    break
                Vg, Fg = clip_mesh(Vg, Fg, lambda v, c=c: float(np.dot(c, v)) + 1e-12)   # (a wall in the cut stays)
            if Fg:
                o = len(outV)
                outV += [np.asarray(v, float)[g] for v in Vg]
                outF += [[a + o for a in f] for f in Fg]
        return outV, outF

    def clip_line(self, P, with_copy=False):
        """A polyline's runs in the domain; with_copy: each as (the index in GENS of the copy it is in, the run)."""
        out = []
        for gi, g in enumerate(self.GENS):
            runs = [list(P)]
            for c in self._cuts_for(g):
                runs = [r for q in runs for r in clip_line(q, lambda v, c=c: float(np.dot(c, v)) + 1e-12) if len(r) > 1]
            out += [(gi, [np.asarray(q, float)[g] for q in r]) if with_copy else [np.asarray(q, float)[g] for q in r]
                    for r in runs]
        return out

    @classmethod
    def to_data(cls, P):
        """Points of the domain (rows) carried back into A, where the map's data are read."""
        P = np.atleast_2d(np.asarray(P, float)).copy()
        if len(cls.GENS) == 1:
            return P
        out = P.copy()
        for g in cls.GENS[1:]:
            inv = np.argsort(g)
            Y = P[:, inv]
            need = (P[:, 1] - P[:, 3] < 0) & (Y[:, 1] - Y[:, 3] >= -1e-12)
            out[need] = Y[need]
        return out

    def images(self, x, region_point=True):
        """x's images (T coordinates) in D, under f4_sphere's elements (oxitic with r1 r4)."""
        b = self.Mb @ np.asarray(x, float)
        out = []
        for g in self.G:
            y = self.Bm @ (g @ b)
            if not np.all(np.isfinite(y)) or y.sum() <= 1e-12:
                continue
            y = y / y.sum()
            if self.inside(y) and all(np.linalg.norm(y - u) > 1e-9 for u in out):
                out.append(y)
        return out



class DomainFull(Domain):
    """Oxitic's full domain, two F4 chambers' worth: the tetrahedron A = T n {b2 >= b4} (corners e1, e2, e3 and
    (e2 + e4) / 2). The swap (b1 <-> b3, b2 <-> b4, about sebtic) carries it onto the other half of T and folds its cut
    face onto itself; the other two half-turns (r1 r4 and b1 <-> b4, b2 <-> b3) keep every shape too, so each shape
    shows twice here, once in each half of A they exchange."""

    CORNERS = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0.5, 0, 0.5]], float)
    LABELS = ["e1", "e2", "e3", "(e2 + e4) / 2"]
    FACES = [(0, "the mirror \u03b22 = 0", (1, 2, 3)),
             (None, "the fold b2 = b4 (the swap b1 \u2194 b3, b2 \u2194 b4 about sebtic, (e2 + e4) / 2 \u2013 (e1 + e3) / 2)",
              (0, 2, 3)),
             (2, "the mirror \u03b23 = 0", (0, 1, 3)), (3, "the mirror \u03b23 + \u03b24 = 0", (0, 1, 2))]
    AXES = [((0.5, 0, 0.5, 0), "the swap (sebtic)")]       # (drawn from corner 3, (e2 + e4) / 2, on the axis)
    V4 = [[0, 1, 2, 3], [2, 3, 0, 1]]
    CUT_VECS = [(0, 1, 0, -1)]
    CUTS = [lambda v: float(v[1] - v[3])]

    @classmethod
    def into(cls, y):
        y = np.asarray(y, float)
        return y if y[1] - y[3] >= -1e-12 else y[[2, 3, 0, 1]]



class DomainF4(Domain):
    """Oxitic's full domain on the F4 chamber: C (where every beta >= 0, the chamber the other F4 maps are drawn on)
    with its neighbour r4 C across beta4 = 0, the tetrahedron T n {b2 >= b1} (corners e2, e3, e4 and (e1 + e2) / 2),
    two chambers' worth. The half-turn r1 r4 (b1 <-> b2, b3 <-> b4, about bimtec's line) carries it onto the other
    half of T and folds its face beta1 = 0 (b1 = b2) onto itself; the swap and b1 <-> b4, b2 <-> b3 keep every
    shape too, so each shows twice here, once in each chamber's half they exchange. The part outside A is the
    swap's image of a part of A."""

    CORNERS = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.5, 0.5, 0, 0]], float)
    LABELS = ["e2", "e3", "e4", "(e1 + e2) / 2"]
    FACES = [(0, "the mirror \u03b22 = 0", (0, 1, 2)),
             (None, "the fold \u03b21 = 0 (b1 = b2; the half-turn r1 r4, b1 \u2194 b2, b3 \u2194 b4, about bimtec's line, "
                    "(e1 + e2) / 2 \u2013 (e3 + e4) / 2)", (1, 2, 3)),
             (2, "the mirror \u03b23 = 0", (0, 2, 3)), (3, "the mirror \u03b23 + \u03b24 = 0", (0, 1, 3))]
    AXES = [((0, 0, 0.5, 0.5), "the half-turn r1 r4 (bimtec's line)")]   # (drawn from corner 3, (e1 + e2) / 2)
    # (the face beta4 = 0 between the two chambers: C on one side, r4 C on the other)
    INNER = [([0, 1, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5], "the F4 chamber's face \u03b24 = 0: C beyond it, "
              "r4 C before it")]
    GENS = [[0, 1, 2, 3], [2, 3, 0, 1]]
    CUT_VECS = [(-1, 1, 0, 0)]
    CUTS = [lambda v: float(v[1] - v[0])]

    @classmethod
    def into(cls, y):
        y = np.asarray(y, float)
        return y if y[1] - y[0] >= -1e-12 else y[[1, 0, 3, 2]]


def clip_mesh(V, F, h):
    """The part of a triangle mesh where h(v) >= 0 (h linear), cut exactly along h = 0."""
    V = [np.asarray(v, float) for v in V]
    hv = [h(v) for v in V]
    NV, NF, memo = list(V), [], {}

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in memo:
            t = hv[a] / (hv[a] - hv[b])
            NV.append(V[a] + t * (V[b] - V[a]))
            memo[k] = len(NV) - 1
        return memo[k]
    for tri in F:
        a, b, c = tri
        ins = [x for x in (a, b, c) if hv[x] >= 0]
        if len(ins) == 3:
            NF.append([a, b, c])
        elif len(ins) == 0:
            continue
        else:
            # (walk the triangle's edges in order, keeping inside corners and the crossings)
            poly = []
            for p, q in ((a, b), (b, c), (c, a)):
                if hv[p] >= 0:
                    poly.append(p)
                if (hv[p] >= 0) != (hv[q] >= 0):
                    poly.append(cut(p, q))
            for j in range(1, len(poly) - 1):
                NF.append([poly[0], poly[j], poly[j + 1]])
    used = sorted({i for f in NF for i in f})
    re = {o: n for n, o in enumerate(used)}
    return [NV[o] for o in used], [[re[i] for i in f] for f in NF]


def clip_line(P, h):
    """The runs of a polyline where h >= 0, cut exactly along h = 0."""
    P = [np.asarray(p, float) for p in P]
    runs, cur = [], []
    for i, p in enumerate(P):
        if h(p) >= 0:
            if not cur and i and h(P[i - 1]) < 0:
                a, b = P[i - 1], p
                cur.append(a + h(a) / (h(a) - h(b)) * (b - a))
            cur.append(p)
        elif cur:
            a, b = P[i - 1], p
            cur.append(a + h(a) / (h(a) - h(b)) * (b - a))
            runs.append(cur)
            cur = []
    if len(cur) > 1:
        runs.append(cur)
    return runs


def centres(group, X, keys_of_lines, dom, n=40000, seed=5, chart=None):
    """A point near the middle of each shape's piece in the domain (T coordinates), for its marker: a region volume's
    point farthest from the other volumes (of many points of the domain, each put in its piece by its signs); a wall
    piece's mesh point farthest from the piece's edge; a line run's point farthest from the run's ends.
    -> [(key, point)]."""
    import sympy as sp
    from collections import defaultdict
    from scipy.spatial import cKDTree
    import exactspec
    SP = exactspec.get(group)
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    key = {k: i for i, k in enumerate(SM["pieces"])}
    fns = [sp.lambdify([exactspec.B], e, "numpy") for e in SP.exprs]
    act = {c: [k for k in range(len(fns)) if c in SP.tags[k]] for c in ("C", "R1", "R4", "Q")}
    out = []
    # (regions: points of the domain, by their pieces' volumes)
    rng = np.random.default_rng(seed)
    P = rng.dirichlet([1, 1, 1, 1], n) @ dom.CORNERS
    Pd = dom.to_data(P)                 # (each point read where the data are, at its image in A)
    cols = [Pd[:, j] for j in range(4)]
    val = np.array([np.broadcast_to(np.asarray(f(cols), float), (n,)) for f in fns]).T
    ch = np.where(Pd[:, 1] > Pd[:, 0], np.where(Pd[:, 3] > Pd[:, 2], 0, 2), np.where(Pd[:, 3] > Pd[:, 2], 1, 3))
    names = ("C", "R1", "R4", "Q")
    vol = np.full(n, -1)
    for i in range(n):
        c = names[ch[i]]
        p = key.get((c, tuple(int(np.sign(val[i, k])) for k in act[c])))
        if p is not None:
            vol[i] = SM["volume"][p]
    ok = vol >= 0
    P, vol = P[ok], vol[ok]
    reg = {}
    for p, v in enumerate(SM["volume"]):
        reg.setdefault(v, SM["region"][p])
    # (chart: distances as the map shows them, and the domain's faces counted as an edge of each piece, so a marker
    #  sits in the middle of the piece one sees)
    Pc = np.asarray(chart(P), float) if chart is not None else P
    if chart is not None:
        Cc = np.asarray(chart(np.asarray(dom.CORNERS, float)), float)
        fd = []
        for _, _, lp in dom.FACES:
            a_, b_, c_ = Cc[list(lp)]
            nrm = np.cross(b_ - a_, c_ - a_)
            fd.append(np.abs((Pc - a_) @ (nrm / np.linalg.norm(nrm))))
        face_d = np.min(fd, axis=0)
    else:
        face_d = np.full(len(P), np.inf)
    for v in sorted(set(vol)):
        mine, other = Pc[vol == v], Pc[vol != v]
        if len(mine) == 0 or len(other) == 0:
            continue
        d, _ = cKDTree(other).query(mine)
        d = np.minimum(d, face_d[vol == v])
        out.append((reg[v], P[vol == v][int(np.argmax(d))]))
    # (walls: each piece's mesh point farthest from its edge)
    for F_ in X["faces"]:
        m = F_["mesh"]
        V, Fa = dom.clip_mesh(m["verts"], [list(map(int, t)) for t in m["faces"]])
        if not Fa:
            continue
        V = np.asarray(V, float)
        Vc = np.asarray(chart(V), float) if chart is not None else V
        # (each connected piece of the face in the domain by itself: a face may lie in the domain in two pieces)
        # (vertices at one place counted as one: the faces' meshes repeat a corner for each triangle)
        weld = {}
        same = [weld.setdefault(tuple(np.round(v, 9)), i) for i, v in enumerate(V)]
        par = list(range(len(V)))

        def rt(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for a, b, c in Fa:
            par[rt(same[b])] = rt(same[a])
            par[rt(same[c])] = rt(same[a])
        comps = defaultdict(list)
        for f in Fa:
            comps[rt(same[f[0]])].append(f)
        for Fp in comps.values():
            cnt = defaultdict(int)
            for a, b, c in Fp:
                for e in ((same[a], same[b]), (same[b], same[c]), (same[c], same[a])):
                    cnt[tuple(sorted(e))] += 1
            rim = sorted({i for e, c in cnt.items() if c == 1 for i in e})
            inner = sorted({same[i] for f in Fp for i in f} - set(rim))
            if not inner or not rim:
                continue
            ar = sum(np.linalg.norm(np.cross(Vc[b] - Vc[a], Vc[c] - Vc[a])) / 2 for a, b, c in Fp)
            if ar < 1e-5:
                continue                # (a piece too small to mark)
            d, _ = cKDTree(Vc[rim]).query(Vc[inner])
            out.append((F_["key"], V[inner[int(np.argmax(d))]]))
    # (lines: each run's point farthest from the run's ends)
    runs = defaultdict(list)
    for sg in X["segments"]:
        if sg.get("key") in keys_of_lines:
            runs[sg["key"]].append(sg)
    for k, sgs in runs.items():
        par = {}

        def root(a):
            while par.setdefault(a, a) != a:
                a = par[a]
            return a
        for sg in sgs:
            a, b = sg["ends"]
            par[root(a)] = root(b)
        comp = defaultdict(list)
        for sg in sgs:
            comp[root(sg["ends"][0])].append(sg)
        for cs in comp.values():
            deg = defaultdict(int)
            for sg in cs:
                for v in sg["ends"]:
                    deg[v] += 1
            Q = np.vstack([np.asarray(sg["pts"], float) for sg in cs])
            Q = Q[dom.inside_rows(Q)]
            if not len(Q):
                continue
            ends = [np.asarray(X["points"][v], float) for v, c in deg.items() if c == 1]
            if ends:
                d, _ = cKDTree(np.array(ends)).query(Q)
                out.append((k, Q[int(np.argmax(d))]))
            else:
                out.append((k, Q[len(Q) // 2]))
    return out


def region_lookup(group):
    """A function: points (T coordinates, rows) -> the region key of each (by its piece's signs), None off the map."""
    import sympy as sp
    import exactspec
    SP = exactspec.get(group)
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    key = {k: i for i, k in enumerate(SM["pieces"])}
    fns = [sp.lambdify([exactspec.B], e, "numpy") for e in SP.exprs]
    act = {c: [k for k in range(len(fns)) if c in SP.tags[k]] for c in ("C", "R1", "R4", "Q")}
    names = ("C", "R1", "R4", "Q")
    # (each piece's own exact reading where there is one, f4_atlas/f4_pieceread.py: the volumes joined some regions
    #  across walls)
    pr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "f4_atlas", "exact", f"f4_pieceread_{group}.pkl")
    PR = pickle.load(open(pr, "rb")) if os.path.exists(pr) else {}
    regs = set(SM["region"].values())          # (a reading naming a wall, a point too near one, is not taken)
    region = {p: PR[p] if PR.get(p) in regs else SM["region"][p] for p in range(len(SM["pieces"]))}

    def look(P):
        P = np.atleast_2d(np.asarray(P, float))
        n = len(P)
        cols = [P[:, j] for j in range(4)]
        val = np.array([np.broadcast_to(np.asarray(f(cols), float), (n,)) for f in fns]).T
        ch = np.where(P[:, 1] > P[:, 0], np.where(P[:, 3] > P[:, 2], 0, 2), np.where(P[:, 3] > P[:, 2], 1, 3))
        out = []
        for i in range(n):
            c = names[ch[i]]
            if not np.all(np.isfinite(val[i])):
                out.append(None)
                continue
            p = key.get((c, tuple(int(np.sign(val[i, k])) for k in act[c])))
            out.append(region[p] if p is not None else None)
        return out
    return look


def triangle_sides(V, F, look, dom, f, grad, eps=1e-6):
    """For each triangle of a wall mesh (domain coordinates; the wall's surface f = 0, with gradient grad, in A): the
    regions read just off the surface on either side, each kept only where that side is in the domain (the same
    region twice where the wall lies inside it). The triangle's
    middle is carried back into A, put on the surface exactly (a flat triangle's middle lies off a curved wall), and
    read a step either way along the normal."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    if not len(F):
        return []
    cen = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3
    cen = cen / cen.sum(1, keepdims=True)
    cd = dom.to_data(cen)
    moved = np.abs(cd - cen).max(1) > 1e-12            # (which middles the swap carried back)
    pts, info = [], []
    for i, y0 in enumerate(cd):
        y = y0.copy()
        for _ in range(8):                             # (Newton onto f = 0 within the plane sum = 1)
            g = np.broadcast_to(np.asarray(grad(y), float), (4,)) - 0.0
            g = g - g.mean()
            gg = g @ g
            if not np.isfinite(gg) or gg < 1e-30:
                break
            y = y - float(f(y)) / gg * g
        n = np.broadcast_to(np.asarray(grad(y), float), (4,)) - 0.0
        n = n - n.mean()
        if not (np.all(np.isfinite(y)) and np.isfinite(n).all() and np.linalg.norm(n) > 1e-15) \
                or np.abs(y - y0).max() > 1e-2:        # (no projection: the triangle's own normal, at its middle)
            y = y0
            tri = V[F[i]]
            tri = tri / tri.sum(1, keepdims=True)
            tri = dom.to_data(tri) if moved[i] else tri
            n = np.linalg.svd(np.vstack([tri[1] - tri[0], tri[2] - tri[0], np.ones(4)]))[2][-1]
        n = n / np.linalg.norm(n)
        pts += [y + eps * n, y - eps * n]
    R = look(np.clip(np.array(pts), 0, None))
    out = []
    for i in range(len(F)):
        s_ = []
        for j in (0, 1):
            q, r = pts[2 * i + j], R[2 * i + j]
            qd = q[[2, 3, 0, 1]] if moved[i] else q
            if r is not None and dom.inside(qd / qd.sum(), 1e-9):
                s_.append(r)
        out.append(tuple(sorted(s_)))     # (one region twice: a wall inside the region, bounding nothing)
    # (a triangle on the domain's face where neither side read: the region just inside the domain, as its patches)
    empty = [i for i, x in enumerate(out) if not x]
    if empty:
        mid = np.asarray(dom.CORNERS, float).mean(0)
        Q = cen[empty] + 1e-7 * (mid - cen[empty])
        for i, r in zip(empty, look(dom.to_data(Q))):
            if r is not None:
                out[i] = (r,)
    return out


# (the planes walls of the map can lie in, by surface: b_s = 0 for the four mirrors, b1 = b2 and b3 = b4 for the F4
#  mirrors beta1 = 0 and beta4 = 0 between T's chambers; each with two coordinates that place a point in it)
PLANES = {0: ((1, 0, 0, 0), [1, 2]), 1: ((0, 1, 0, 0), [0, 2]), 2: ((0, 0, 1, 0), [0, 1]), 3: ((0, 0, 0, 1), [0, 1]),
          4: ((-1, 1, 0, 0), [1, 2]), 5: ((0, 0, -1, 1), [0, 2])}


def wall_cover(meshes, s):
    """A function: points (T coordinates, rows) in the plane of surface s (PLANES) -> whether one of the wall meshes
    there covers each (a point-in-triangle test in that plane, through the triangles nearest it)."""
    from scipy.spatial import cKDTree
    keep = PLANES[s][1]
    tri = [np.asarray(m_["verts"], float)[np.asarray(m_["faces"], int)] for m_ in meshes if len(m_["faces"])]
    if not tri:
        return lambda P: np.zeros(len(P), bool)
    T3 = np.concatenate(tri)
    T3 = T3 / T3.sum(-1, keepdims=True)
    T2 = T3[:, :, keep]
    tree = cKDTree(T2.mean(1))
    reach = float(np.max(np.linalg.norm(T2 - T2.mean(1, keepdims=True), axis=-1))) + 1e-9

    def covered(P):
        P = np.atleast_2d(np.asarray(P, float))
        P2 = (P / P.sum(1, keepdims=True))[:, keep]
        out = np.zeros(len(P2), bool)
        for n, near in enumerate(tree.query_ball_point(P2, reach)):
            if not near:
                continue
            a, b, c = T2[near, 0], T2[near, 1], T2[near, 2]
            v0, v1, v2 = c - a, b - a, P2[n] - a
            d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
            d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
            den = d00 * d11 - d01 * d01
            ok = np.abs(den) > 1e-20
            u = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, den, 1), -1)
            v = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, den, 1), -1)
            out[n] = bool(((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)).any())
        return out
    return covered


def cut_caps(group, dom, corners=(0, 2, 3), start=16, depth=6, covered=None):
    """The domain's cut face (b2 = b4: the triangle e1, e3, (e2 + e4) / 2) split among the regions it crosses: small
    triangles, each in the region all its corners and middle read (refined where they differ, down to
    1 / (start * 2^depth) of the face) -> {region key: [triangle (3 points, T coordinates)]}."""
    from collections import defaultdict
    look = region_lookup(group)
    A, B, C = (np.asarray(dom.CORNERS[i], float) for i in corners)
    tris = []
    for i in range(start):
        for j in range(start - i):
            p = lambda a, b: A + (B - A) * a / start + (C - A) * b / start   # noqa: E731
            tris.append((p(i, j), p(i + 1, j), p(i, j + 1)))
            if j < start - i - 1:
                tris.append((p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)))
    out = defaultdict(list)
    mid = np.asarray(dom.CORNERS, float).mean(0)   # (each point read a hair inside the domain: a face may be a
    #                                                 plane of the arrangement, where a sign is 0 and no piece matches)
    for lev in range(depth + 1):
        if not tris:
            break
        pts = np.array([q for t in tris for q in (*t, sum(t) / 3)])
        r = look(dom.to_data(pts + 1e-7 * (mid - pts)))
        if covered is not None:         # (on a mirror: where a wall of the map covers the face, no region's patch)
            r = ["wall" if w else x for x, w in zip(r, covered(pts))]
        nxt = []
        for n, t in enumerate(tris):
            rr = r[4 * n:4 * n + 4]
            if (len(set(rr)) == 1 and rr[0] is not None) or lev == depth or len(tris) > 60000:
                if rr[3] is not None and rr[3] != "wall":
                    out[rr[3]].append(t)
                continue
            a, b, c = t
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            nxt += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        tris = nxt
    return out
