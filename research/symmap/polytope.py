"""Any finite group's isogonal polytopes, generically: a group given by its elements (4x4, exact), the domain's seed
map x = W b, and from them

  * classify(points b) -> each point's shape key: the hull of the orbit (Qhull, off.compute_convex_hull), its cells,
    faces and edges in classes under the group, hashed as the hyic and contic atlases hash them (the same keys);
  * describe(b): vertices, the cell / face / edge classes, the signature text;
  * surfaces(samples): GUIDE 1.1 for a new symmetry: the walls' candidate surfaces, exactly. At every sample seed, for
    every pair of neighbouring cells (one of them at vertex 0: the group carries every pair to one such), the
    polynomial in b saying the two cells' vertices lie in one hyperplane (a 5 x 5 determinant of orbit points, of
    degree 4). Where it vanishes the two cells merge and the hull changes: every wall lies on one of them. Each is
    factored by Singular over the field (spec.factor) and a factor kept when it changes sign in the domain.
  * check_cells(surfaces, samples): the completeness check: no two samples with the same signs on every surface read
    different shapes. A failure means a wall is missing.

    G = Group(elements_exact, W_exact, d)       (d: None for Q, 5 for Q(sqrt5), ...)
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import sympy as sp
from scipy.spatial import cKDTree

from .definition import RESEARCH

REPO = os.path.dirname(RESEARCH)
sys.path.insert(0, os.path.join(REPO, "src"))
from four_d_vertex_generator.local_view import hull_edges  # noqa: E402
from four_d_vertex_generator.off import compute_convex_hull  # noqa: E402

B = sp.symbols("b1 b2 b3 b4")


def closure(gens, exact=True):
    """The group the 4x4 matrices generate (sympy matrices: exact; else floats)."""
    if exact:
        gens = [sp.Matrix(g) for g in gens]
        key = lambda m: tuple(sp.nsimplify(v) if False else v for v in m)   # noqa: E731
        out = {tuple(sp.eye(4)): sp.eye(4)}
        todo = [sp.eye(4)]
        while todo:
            g = todo.pop()
            for s in gens:
                h = (s * g).applyfunc(sp.nsimplify if False else sp.radsimp)
                k = tuple(sp.expand(v) for v in h)
                if k not in out:
                    out[k] = h
                    todo.append(h)
                    if len(out) > 20000:
                        raise ValueError("the group does not close")
        return list(out.values())
    out = {tuple(np.round(np.eye(4), 7).ravel()): np.eye(4)}
    todo = [np.eye(4)]
    while todo:
        g = todo.pop()
        for s in gens:
            h = s @ g
            k = tuple(np.round(h, 7).ravel())
            if k not in out:
                out[k] = h
                todo.append(h)
    return list(out.values())


def _classes(items, perms):
    index = {it: i for i, it in enumerate(items)}
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in perms:
        for i, it in enumerate(items):
            j = index.get(frozenset(int(p[v]) for v in it))
            if j is None:
                raise ValueError("hull not symmetric")
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _arrangement_key(faces, cells, cell_sets, face_sets, edge_sets, valence, cc, fc, ec):
    """How the cells, faces and edges fit together at vertex 0, refined over neighbours and hashed (hyic_atlas/group.py,
    contic_atlas/group.py: the same keys)."""
    size = {}
    for kind, classes in (("c", cc), ("f", fc), ("e", ec)):
        for cl in classes:
            for i in cl:
                size[(kind, i)] = len(cl)
    lab, nbr = {}, {}
    eix = {e: i for i, e in enumerate(edge_sets)}
    for i, f in enumerate(faces):
        if 0 not in f:
            continue
        lab[("f", i)] = f"f{len(f)}:{size[('f', i)]}"
        k = f.index(0)
        for w in (f[k - 1], f[(k + 1) % len(f)]):
            e = ("e", eix[frozenset((0, w))])
            lab[e] = f"e{valence[edge_sets[e[1]]]}:{size[e]}"
            nbr.setdefault(("f", i), []).append(e)
            nbr.setdefault(e, []).append(("f", i))
    for j, c in enumerate(cells):
        at = [f for f in c if 0 in faces[f]]
        if not at:
            continue
        lab[("c", j)] = f"c{len(cell_sets[j])}.{len(c)}:{size[('c', j)]}"
        for f in at:
            nbr.setdefault(("c", j), []).append(("f", f))
            nbr.setdefault(("f", f), []).append(("c", j))
    for _ in range(4):
        lab = {n: hashlib.sha1((lab[n] + "|" + ",".join(sorted(lab[m] for m in nbr.get(n, [])))).encode()).hexdigest()[:16]
               for n in lab}
    return hashlib.sha1(",".join(sorted(lab.values())).encode()).hexdigest()[:12]


class Group:
    def __init__(self, elements, W, d=None, gens=None):
        self.E = [sp.Matrix(g) for g in elements]
        self.W = sp.Matrix(W)                       # (x = W b: the domain's corners as columns)
        self.d = d
        self.Ef = np.array([np.array(g.evalf(30), float) for g in self.E])
        self.Wf = np.array(self.W.evalf(30), float)
        self.gens = self.Ef if gens is None else np.asarray(gens, float)
        self.order = len(self.E)

    # ---------------------------------------------------------------- readings
    def x(self, b):
        return self.Wf @ np.asarray(b, float)

    def orbit(self, b, tol=1e-9):
        x = self.x(b)
        P = self.Ef @ x
        tree = cKDTree(P)
        seen = np.full(len(P), -1)
        keep = []
        for i in range(len(P)):
            if seen[i] >= 0:
                continue
            for j in tree.query_ball_point(P[i], tol * max(1.0, np.linalg.norm(x))):
                seen[j] = i
            keep.append(i)
        return P[keep], np.array(keep)

    def hull(self, b, hull_tol=1e-9):
        V, idx = self.orbit(b)
        if len(V) < 5 or np.linalg.matrix_rank(V - V.mean(0), 1e-9 * np.abs(V).max()) < 4:
            return None
        Vn = V / np.linalg.norm(V[0])
        faces, cells = compute_convex_hull(Vn, tol=hull_tol)
        return V, idx, faces, cells

    def describe(self, b, hull_tol=1e-9):
        try:
            H = self.hull(b, hull_tol)
        except Exception:                           # noqa: BLE001  (a hull that does not close reads nothing)
            return None
        if H is None:
            return None
        V, idx, faces, cells = H
        tree = cKDTree(V)
        perms = []
        for g in self.gens:
            dd, p = tree.query(V @ g.T)
            if dd.max() > 1e-6 * max(1.0, np.abs(V).max()):
                return None
            perms.append(p)
        edges = hull_edges(faces)
        face_sets = [frozenset(f) for f in faces]
        cell_sets = [frozenset(v for f in c for v in faces[f]) for c in cells]
        edge_sets = [frozenset(e) for e in edges]
        valence = {e: 0 for e in edge_sets}
        for c in cells:
            for e in {frozenset(e) for f in c for e in zip(faces[f], faces[f][1:] + faces[f][:1])}:
                if e in valence:
                    valence[e] += 1
        try:
            cc, fc, ec = _classes(cell_sets, perms), _classes(face_sets, perms), _classes(edge_sets, perms)
        except ValueError:
            return None
        desc = lambda classes, label: sorted((len(cl), label(cl[0])) for cl in classes)   # noqa: E731
        info = {"vertices": len(V),
                "cells": desc(cc, lambda i: (len(cell_sets[i]), len(cells[i]))),
                "faces": desc(fc, lambda i: len(face_sets[i])),
                "edges": desc(ec, lambda i: valence[edge_sets[i]]),
                "key": _arrangement_key(faces, cells, cell_sets, face_sets, edge_sets, valence, cc, fc, ec),
                "_hull": (V, faces, cells, cell_sets)}
        info["signature"] = (f"{info['vertices']}: cells " + "+".join(f"{n}x[{v}v{f}f]" for n, (v, f) in info["cells"])
                             + " | faces " + "+".join(f"{n}x{s}g" for n, s in info["faces"])
                             + " | edges " + "+".join(f"{n}x{k}" for n, k in info["edges"]))
        return info

    def classify(self, points, tol=1e-7):
        out = []
        for b in points:
            i = self.describe(b, hull_tol=tol)
            out.append(None if i is None else i["key"])
        return out

    # ---------------------------------------------------------------- exact surfaces
    def _coplanar_poly(self, rows):
        """det [g x(b), 1] over five orbit points (element indices): zero when they lie in one hyperplane."""
        xb = self.W * sp.Matrix(B)
        Mx = sp.Matrix([[*(self.E[r] * xb).T, 1] for r in rows])
        return sp.expand(Mx.det(method="berkowitz"))

    def candidate_rows(self, b, hull_tol=1e-9):
        """At the seed b: for each pair of neighbouring cells (one at vertex 0), five element indices: four spanning
        the first cell's hyperplane and one vertex of the second off it."""
        H = self.hull(b, hull_tol)
        if H is None:
            return []
        V, idx, faces, cells = H
        cell_sets = [sorted({v for f in c for v in faces[f]}) for c in cells]
        cell_faces = [set(c) for c in cells]
        out = set()
        for a, ca in enumerate(cell_sets):
            if 0 not in ca:
                continue
            Q = V[ca]
            # four points of cell a spanning its hyperplane, vertex 0 first
            span = [0]
            for v in ca[1:]:
                if np.linalg.matrix_rank(np.array([V[w] - V[0] for w in span[1:] + [v]]), 1e-9) == len(span):
                    span.append(v)
                if len(span) == 4:
                    break
            if len(span) < 4:
                continue
            n = np.linalg.svd(np.array([V[w] - V[0] for w in span[1:]]))[2][-1]
            for c, cb in enumerate(cell_sets):
                if c == a or not (cell_faces[a] & cell_faces[c]):
                    continue
                off = max((v for v in cb if v not in ca), key=lambda v: abs((V[v] - V[0]) @ n), default=None)
                if off is None:
                    continue
                out.add(tuple(int(idx[w]) for w in span) + (int(idx[off]),))
        return sorted(out)

    def surfaces(self, samples, log=print, cache=None):
        """The candidate wall surfaces over the samples' hulls, as irreducible factors (sympy expressions), without the
        domain's faces b_k and without the ones that keep one sign at every sample. cache: a json file keeping each
        row's factors as they are found (a large group's rows take hours; a stopped run picks up from it)."""
        import json
        from .spec import factor
        rows = set()
        for b in samples:
            rows |= set(self.candidate_rows(b))
        log(f"{len(rows)} neighbouring-cell pairs over {len(samples)} samples")
        done = {}
        if cache and os.path.exists(cache):
            try:
                done = json.load(open(cache))
            except ValueError:
                done = {}
        todo = [r for r in sorted(rows) if ",".join(map(str, r)) not in done]
        log(f"{len(rows) - len(todo)} rows from the cache, {len(todo)} to do")
        polys = {}
        for n_, r in enumerate(todo):
            p = self._coplanar_poly(r)
            rk = ",".join(map(str, r))
            if p == 0:
                done[rk] = []
            else:
                P = sp.Poly(p, *B)
                c = P.coeffs()[0]
                key = sp.srepr(sp.expand(p / c))
                if key in polys:
                    done[rk] = done[polys[key]]
                else:
                    done[rk] = factor(p, B, self.d)
                    polys[key] = rk
            if cache and (n_ % 10 == 9 or n_ == len(todo) - 1):
                json.dump(done, open(cache + ".tmp", "w"))
                os.replace(cache + ".tmp", cache)
        texts = sorted({t for r in rows for t in done[",".join(map(str, r))]})
        log(f"{len(texts)} distinct factors")
        facs = []
        from .field import field
        F = field(self.d) if self.d else None
        for t in texts:
            f = sp.sympify(t, locals={"sqrt": sp.sqrt, **{str(b): b for b in B}})
            if sp.Poly(f, *B).total_degree() == 1 and len(f.free_symbols) == 1:
                continue                            # (a face of the domain)
            if any(_same(f, g, F) for g in facs):
                continue
            facs.append(f)
        S = np.asarray(samples, float)
        keep = []
        for f in facs:
            fn = sp.lambdify([B], f, "numpy")
            v = np.array([float(fn(s)) for s in S])
            if (v > 1e-12).any() and (v < -1e-12).any():
                keep.append(f)
        log(f"{len(facs)} irreducible factors, {len(keep)} changing sign in the domain")
        return keep

    def check_cells(self, surfaces, samples, keys=None):
        """Every sign cell of the surfaces one shape at the samples: -> {signs: set of keys} for the cells that fail.
        keys: the samples' shapes, if already read (they do not change between rounds)."""
        fns = [sp.lambdify([B], f, "numpy") for f in surfaces]
        keys = self.classify(samples) if keys is None else keys
        cells = {}
        for b, k in zip(samples, keys):
            if k is None:
                continue
            s = tuple(int(np.sign(float(f(b)))) for f in fns)
            cells.setdefault(s, set()).add(k)
        return {s: ks for s, ks in cells.items() if len(ks) > 1}, keys


def _same(e, f, F=None):
    """e and f one surface: proportional, exactly (crosswise in the field's s form: no division)."""
    p, q = sp.Poly(sp.expand(e), *B).as_dict(), sp.Poly(sp.expand(f), *B).as_dict()
    if p.keys() != q.keys():
        return False
    m = next(iter(p))
    z = (lambda t: F.to_s(t) == 0) if F else (lambda t: sp.expand(sp.radsimp(t)) == 0)
    return all(z(sp.expand(p[k] * q[m] - q[k] * p[m])) for k in p)


def domain_samples(n, seed=0, margin=1e-3):
    """n points spread over the domain (b >= margin, summing to 1)."""
    rng = np.random.default_rng(seed)
    S = rng.dirichlet(np.ones(4), n)
    S = margin + (1 - 4 * margin) * S
    return S


def find_surfaces(S, n_rows=24, n_check=600, seed=0, log=print, sheets=None, rounds=4):
    """`python -m symmap <name> surfaces [sheets]`: the definition's group's candidate wall surfaces (Group.surfaces
    at n_rows samples), then the completeness check at n_check more (every sign cell one shape; near the domain's
    faces too). Where a sign cell holds two shapes a wall is missing: that cell's samples are added to the rows and
    the surfaces found again, up to `rounds` times; what still fails is reported. A definition of several sheets
    gives a group per sheet (group(i)), each sheet written to <out_dir>/<name>_surfaces_<i>.json; one sheet to
    <out_dir>/<name>_surfaces.json."""
    import json
    from collections import Counter
    many = len(S.sheets) > 1
    out_all = {}
    for i in (sheets if sheets is not None else range(len(S.sheets))):
        G = S.group(i) if many else S.group()
        rows = list(domain_samples(n_rows, seed))
        chk = np.vstack([domain_samples(n_check, seed + 1), domain_samples(n_check // 3, seed + 2, margin=1e-4)])
        kpath = S.out(f"surface_rows_{i}_keys" if many else "surface_rows_keys")    # (the samples' shapes, read once:
        try:                                                                        #  kept with the search's cache)
            ck = json.load(open(kpath))
            keys = ck["keys"] if ck.get("n") == len(chk) and ck.get("seed") == seed else None
        except (FileNotFoundError, ValueError):
            keys = None
        if keys is None:
            keys = G.classify(chk)
            json.dump({"n": len(chk), "seed": seed, "keys": keys}, open(kpath, "w"))
        for rnd in range(rounds):
            surfs = G.surfaces(rows, log=log, cache=S.out(f"surface_rows_{i}" if many else "surface_rows"))
            bad, keys = G.check_cells(surfs, chk, keys)
            log(f"{S.sheets[i]} round {rnd + 1}: {len(surfs)} surfaces; sign cells with two shapes: {len(bad)}")
            if not bad:
                break
            fns = [sp.lambdify([B], f, "numpy") for f in surfs]
            for b in chk:                                       # (the failing cells' samples: their hulls hold the
                sg = tuple(int(np.sign(float(f(b)))) for f in fns)   #  missing wall's cell pair)
                if sg in bad:
                    rows.append(b)
        out = {"surfaces": [sp.sstr(f) for f in surfs], "samples": len(chk), "rows": len(rows),
               "shapes read": dict(Counter(keys)),
               "cells with two shapes": [{"signs": list(s_), "keys": sorted(k)} for s_, k in bad.items()]}
        os.makedirs(S.out_dir, exist_ok=True)
        json.dump(out, open(S.out(f"surfaces_{i}" if many else "surfaces"), "w"), indent=1)
        log(f"{S.sheets[i]}: {len(surfs)} surfaces; {len(chk)} check samples read {len(set(keys) - {None})} shapes; "
            f"sign cells with two shapes: {len(bad) or 'none'}")
        out_all[i] = out
    return out_all


# ------------------------------------------------------------------------------------------------ degenerate (flat)
# A seed whose orbit spans fewer than four dimensions makes no polychoron: on the prism mirror h = 0 a polyhedron, at
# the prism axis a dyad. They are read here, named as Bowers names the 3D isogonals (polytope.net/hedrondude/sym3.htm),
# and shown on the maps as degenerate, apart from the polychora.
POLYHEDRA = {   # (vertices, ((face size, count), ...)) -> (short name, full name)
    (120, ((4, 30), (6, 20), (10, 12))): ("grid", "Great Rhombicosidodecahedron"),
    (60, ((3, 80), (5, 12))): ("snid", "Snub Dodecahedron"),
    (60, ((3, 20), (10, 12))): ("tid", "Truncated Dodecahedron"),
    (60, ((5, 12), (6, 20))): ("ti", "Truncated Icosahedron"),
    (60, ((3, 20), (4, 30), (5, 12))): ("srid", "Small Rhombicosidodecahedron"),
    (12, ((3, 20),)): ("ike", "Icosahedron"),
    (20, ((5, 12),)): ("doe", "Dodecahedron"),
    (30, ((3, 20), (5, 12))): ("id", "Icosidodecahedron"),
    (48, ((4, 12), (6, 8), (8, 6))): ("girco", "Great Rhombicuboctahedron"),
    (24, ((3, 32), (4, 6))): ("snic", "Snub Cube"),
    (24, ((3, 8), (8, 6))): ("tic", "Truncated Cube"),
    (24, ((4, 6), (6, 8))): ("toe", "Truncated Octahedron"),
    (24, ((3, 8), (4, 18))): ("sirco", "Small Rhombicuboctahedron"),
    (12, ((3, 8), (4, 6))): ("co", "Cuboctahedron"),
    (6, ((3, 8),)): ("oct", "Octahedron"),
    (8, ((4, 6),)): ("cube", "Cube"),
    (4, ((3, 4),)): ("tet", "Tetrahedron"),
    (12, ((3, 4), (6, 4))): ("tut", "Truncated Tetrahedron"),
}
# (Bowers's variants: the same polyhedron isogonal under a smaller symmetry, with its own name)
VARIANTS = {("toe", "tettic"): ("gratet", "Great Rhombitetratetrahedron"),
            ("co", "tettic"): ("ratet", "Rhombitetratetrahedron"),
            ("co", "kitettic"): ("ratet", "Rhombitetratetrahedron"),
            ("ike", "pyritic"): ("pyrike", "Pyritic Icosahedron"),
            ("ike", "kitettic"): ("snit", "Snub Tetrahedron"),
            ("sirco", "pyritic"): ("pysnic", "Pyritosnub Cube")}


def symmetry_3d(blocks):
    """Bowers's name of a 3D polyhedral group from its elements (3 x 3)."""
    n = len({tuple(np.round(m, 6).ravel()) for m in blocks})
    chiral = all(np.linalg.det(m) > 0 for m in blocks)
    inv = any(np.allclose(m, -np.eye(3)) for m in blocks)
    return {120: "doic", 60: "kidoic", 48: "cubic", 12: "kitettic"}.get(n) or (
        ("kicubic" if chiral else "pyritic" if inv else "tettic") if n == 24 else f"order {n}")


def _flat_describe(self, b, tol=1e-9):
    """A seed making no polychoron: its orbit's span (a polyhedron, a polygon, a dyad) read and named, or None where
    the orbit spans 4 dimensions (a polychoron: describe) or nothing can be read."""
    from collections import Counter
    from scipy.spatial import ConvexHull
    V, _idx = self.orbit(b)
    U, sv, Wt = np.linalg.svd(V, full_matrices=False)
    r = int((sv > 1e-9 * sv[0]).sum())
    if r >= 4:
        return None
    if len(V) == 2:
        return {"dim": 1, "vertices": 2, "id": "dyad", "name": "Dyad", "faces": "", "symmetry": "dyadic",
                "key": "flat-dyad", "signature": "2: dyad"}
    if r != 3:
        return None
    B3 = Wt[:3]                                         # (the orbit's 3-space)
    P = V @ B3.T
    H = ConvexHull(P)
    planes = {}
    for s, eq in zip(H.simplices, H.equations):
        k = tuple(np.round(eq / np.abs(eq).max(), 7))
        planes.setdefault(k, set()).update(int(v) for v in s)
    faces = [sorted(f) for f in planes.values()]
    sizes = tuple(sorted(Counter(len(f) for f in faces).items()))
    blocks = []
    for g in self.Ef:                                   # (the group acting on that 3-space)
        m = B3 @ g @ B3.T
        if np.allclose(B3 @ g @ (np.eye(4) - B3.T @ B3), 0, atol=1e-9):
            blocks.append(m)
    sym = symmetry_3d(blocks)
    base = POLYHEDRA.get((len(V), sizes))
    at0 = sorted(len(f) for f in faces if 0 in f)
    key = "flat-" + hashlib.sha1(f"{len(V)}|{sizes}|{at0}|{sym}".encode()).hexdigest()[:10]
    if base is None:
        sid, full = f"flat{len(V)}", f"a {len(V)}-vertex polyhedron"
    else:
        sid, full = VARIANTS.get((base[0], sym), base)
    return {"dim": 3, "vertices": len(V), "id": sid, "name": full, "same": base[0] if base and sid != base[0] else None,
            "faces": " + ".join(f"{n}×{s}g" for s, n in sizes), "symmetry": sym, "key": key,
            "signature": f"{len(V)}: flat {sid} ({sym})"}


Group.flat_describe = _flat_describe
