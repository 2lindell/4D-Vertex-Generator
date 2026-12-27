"""The most even seed of every decaic, kidecaic and iodecaic shape (optimized_seeds<tag>.json, optimized .off files).

As swirlprism_atlas/exact_seeds.py. A shape's vertices are the orbit of x = beta W5 (exact, integer in beta). Every edge
joins the seed's vertex x to an image g x (g = sign * perm), and its squared length is a quadratic form in the betas,

    q_g(beta) = |x - g x|^2 = beta M M^T beta^T,  M = W5 - sign * W5[:, perm]      (integer M).

While the seed stays in the shape its edges are the same orbits, so the ratio of the longest to the shortest edge is
R(beta) = sqrt(max_g q_g / min_g q_g), a function of beta alone. The most even seed minimises R over the shape:

  * the locus: a point is fixed; a line, a wall: its equations (the arrangement's planes the shape's face lies on, or
    the curved surface a kidecaic / iodecaic wall lies on); a region: free;
  * staying in the shape: every form of the seed's polychoron (forms.region_conditions) that is not zero at the seed
    keeps its sign (these are where the polychoron changes);
  * domain: beta >= 0, b1 >= b4.

Found as: minimise t subject to t >= q_g >= 1 for every edge orbit (the forms are homogeneous: the scale is free), the
locus, and the sign conditions (SLSQP); then polished: the longest orbits within 1e-7 of the longest made equal, the
shortest likewise, the active sign conditions held at 0, and the minimum's own condition (Lagrange) solved by Newton's
method at 40 digits. Checked: the point is still the shape (same polytope: arrangement key or incidences), every
orbit lies between the shortest and longest, R rises on a ring of small steps on the locus. A minimum where a sign
condition is active is on the shape's edge: the shape gets as even as that only in the limit, and its .off uses a seed
a little inside (the last point still the shape on the way from the start).

    DECAIC_SUB=full|ki|io python optimize_seeds.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import minimize

import forms as F
import group as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "src"))
from four_d_vertex_generator.local_view import hull_edges  # noqa: E402
from four_d_vertex_generator.off import to_4off  # noqa: E402

mp.mp.dps = 40
B = sp.symbols("b1 b2 b3 b4")
OFF_DIR = os.path.join(ROOT, "optimized_off", {"full": "decaic", "ki": "kidecaic", "io": "iodecaic", "pen": "pennic", "kipen": "kipennic"}.get(G.SUB, G.SUB))
W5I = G.W5.astype(int)


# ---------------------------------------------------------------------------------------------------------------- shapes
def plane_text(c):
    return " + ".join(f"({int(a)})*{v}" for a, v in zip(c, ["b1", "b2", "b3", "b4"]) if a)


def decaic_shapes():
    """The 27 decaic shapes: exact seed (the arrangement face's point) and the planes its face lies on."""
    S = json.load(open("decaic_shapes.json"))["shapes"]
    A = json.load(open("arrangement.json"))
    planes = [tuple(b) for b in A["boundary"]] + [tuple(p) for p in A["planes"] if list(p) not in A["boundary"]]
    out = []
    for s in S:
        seed = [float(Fraction(v)) for v in s["seed_beta_exact"]]
        face = next(f for f in A["faces"] if [float(Fraction(v)) for v in f["point"]] == seed)
        zero = [planes[i] for i, v in enumerate(face["signs"]) if v == 0]
        out.append({"name": s["name"], "kind": {3: "region", 2: "wall", 1: "line", 0: "point"}[s["degrees"]],
                    "degrees": s["degrees"], "seed": seed, "locus": independent([plane_text(c) for c in zero], seed),
                    "hull_tol": 1e-9})
    add_pieces(out, [(f["dim"], [float(Fraction(v)) for v in f["point"]],
                      [plane_text(planes[i]) for i, v in enumerate(f["signs"]) if v == 0]) for f in A["faces"]],
               {k: n["name"] for s_, n in zip(json.load(open("shapes.json"))["shapes"], S) for k in s_["keys"]})
    return out


def _face_key(item):
    return G.label(item)[1]


def add_pieces(shapes, faces, key_to_name):
    """A shape can lie on more than one face of the domain with different loci (sabipard: on b2 = 0 and on b3 = 0).
    Every face of the shape's own dimension is classified, and each distinct locus becomes a piece (a seed on it and
    its equations): optimise_best / centre_best try every piece and keep the best."""
    with Pool(4) as pool:
        K = pool.map(_face_key, [f[1] for f in faces], chunksize=4)
    by = {s["name"]: s for s in shapes}
    for s in shapes:
        s["pieces"] = [{"seed": s["seed"], "locus": s["locus"]}]
    seen = {s["name"]: {tuple(sorted(s["locus"]))} for s in shapes}
    for (dim, point, zeros), k in zip(faces, K):
        n = key_to_name.get(k)
        if n is None or n not in by or dim != by[n]["degrees"] or dim in (0, 3):
            continue
        loc = independent(zeros, point)
        sig = tuple(sorted(loc))
        if sig not in seen[n]:
            seen[n].add(sig)
            by[n]["pieces"].append({"seed": point, "locus": loc})


def optimise_best(shape):
    """optimise on every piece of the shape; the best (least R) is the shape's, the others are recorded."""
    pieces = shape.get("pieces") or [{"seed": shape["seed"], "locus": shape["locus"]}]
    res = []
    for i, pc in enumerate(pieces):
        r = optimise({**shape, "seed": pc["seed"], "locus": pc["locus"]})
        r["piece"] = i
        res.append(r)
    best = min(res, key=lambda r: r["R"])
    pr = shape.get("prior")                     # (the shape's earlier result: kept where it is lower, if still the shape)
    if pr and best.get("status", "").split(" ")[0] != "point":
        seed = np.asarray(shape["seed"], float); seed = seed / seed.sum()
        tol = shape.get("hull_tol", 1e-9)
        key0 = G.label(seed, tol)[1]
        ok = lambda x: x is not None and same_shape(np.asarray(x, float) / np.sum(x), seed, key0, tol)
        near = (pr.get("off_R") is not None and pr.get("R") is not None and pr["off_R"] <= pr["R"] * 1.01
                and ok(pr.get("off_seed")))     # (an infimum on the edge is not the shape: its written point, within 1%)
        if pr.get("R") is not None and pr["R"] < best["R"] * (1 - 1e-9) and (ok(pr.get("best")) or near):
            best.update({"best": pr["best"], "R": pr["R"], "status": pr["status"],
                         "prior": "the earlier run's best kept (lower R than this run's)"})
        if pr.get("off_R") is not None and pr["off_R"] < best.get("off_R", np.inf) * (1 - 1e-9) and ok(pr.get("off_seed")):
            best.update({"off_seed": pr["off_seed"], "off_R": pr["off_R"],
                         "prior_off": "the earlier run's written point kept (lower R than this run's)"})
            if pr["off_R"] < best["R"]:          # (lower than all this run found: it is the shape's best)
                best.update({"best": pr["off_seed"], "R": pr["off_R"], "status": "the earlier run's written point: a "
                             "lower R than this run found (a local best inside the shape, not an exact minimum)"})
    if len(res) > 1:
        best["pieces"] = [{"piece": r["piece"], "locus": r["locus"], "R": r["R"], "best": r["best"], "status": r["status"]}
                          for r in res]
    return best


EDGE_NAMES = {"ki": [("sabosid", {3: 120, 4: 420, 5: 120, 8: 60}), ("gypbosid", {3: 360, 4: 300, 8: 120}),
                     ("sigwebosid", {3: 300, 4: 300, 7: 60}), ("gigwebosid", {3: 240, 4: 360, 8: 60}),
                     ("tetbosid", {3: 300, 4: 120, 5: 60, 6: 60}), ("petbosid", {3: 420, 4: 60, 5: 60, 6: 60})],
              "io": [("sosbid", {3: 120, 4: 300, 5: 240}), ("gosbid", {3: 360, 4: 60, 5: 240, 6: 60}),
                     ("tetosbid", {3: 240, 4: 240}), ("petosbid", {3: 360, 4: 180})]}


def snub_shapes():
    """The kidecaic / iodecaic shapes of their own (not on a mirror): the map's regions and walls, and the gippid line
    (snad under kidecaic, gippid under iodecaic). Shapes on the mirrors are the decaic ones (same orbits)."""
    W = json.load(open(G.fname("wall_shapes")))["shapes"]
    out, k = [], {"region": 0, "wall": 0}
    for t in W:
        e = {int(a): v for a, v in t["edges_by_valence"].items()}
        kind = "region" if t["kind"] == "region" else "wall"
        name = next((n for n, ed in EDGE_NAMES[G.SUB] if ed == e), None)
        if name is None and e == {3: 360, 4: 180, 5: 120, 6: 60, 8: 60, 10: 60}:
            name = "mebosid" if t["map_type"] == 0 else "gabosid"            # (map type 0: nearer gabred)
        if name is None:
            k[kind] += 1
            name = f"new_{kind}_{k[kind]:02d}_{t['vertices']}v_{t['cells']}c"
        if t["kind"] == "wall (fold)":
            locus = ["b1 - b4"]
        elif kind == "wall":
            locus = [max(t["surfaces"], key=t["surfaces"].get)]
        else:
            locus = []
        out.append({"name": name, "kind": kind, "degrees": 3 if kind == "region" else 2, "seed": t["seed_beta"],
                    "locus": locus, "hull_tol": 1e-9 if kind == "region" else 1e-7})
    # (regions the dense edge survey added, told apart by their arrangement keys)
    seen = {G.label(np.asarray(o["seed"]) / np.sum(o["seed"]))[1] for o in out if o["kind"] == "region"}
    try:
        zones = json.load(open(G.fname("edge_survey")))["zones"]
    except FileNotFoundError:
        zones = {}
    for z in zones.values():
        for t in z["types"]:
            if t["known_region"] is not None:
                continue
            kk = G.label(t["example"])[1]
            if kk in seen:
                continue
            seen.add(kk)
            sg = t["signature"]
            nc = sum(int(a) for a in re.findall(r"(\d+)x\[", sg.split("|")[0]))
            k["region"] += 1
            out.append({"name": f"new_region_{k['region']:02d}_{sg.split(':')[0]}v_{nc}c", "kind": "region", "degrees": 3,
                        "seed": t["example"], "locus": [], "hull_tol": 1e-9})
    # (wall shapes the closure check found)
    try:
        nw = json.load(open(G.fname("snub_closure")))["new_wall_shapes"]
    except FileNotFoundError:
        nw = {}
    for w in nw.values():
        k["wall"] += 1
        nc = sum(int(a) for a in re.findall(r"(\d+)x\[", w["signature"].split("|")[0]))
        out.append({"name": f"new_wall_{k['wall']:02d}_120v_{nc}c",
                    "kind": "wall", "degrees": 2, "seed": w["seed"], "locus": [w["surface"]], "hull_tol": 1e-7})
    g = np.array([1, 11, 11, 1]) / 24
    out.append({"name": "snad" if G.SUB == "ki" else "gippid", "kind": "line", "degrees": 1, "seed": g.tolist(),
                "locus": ["b1 - b4", "b2 - b3"], "hull_tol": 1e-9})
    return out


def independent(texts, seed):
    """The locus equations, reduced to independent ones (by their gradients at the seed)."""
    keep, grads = [], []
    for t in texts:
        e = sp.sympify(t)
        g = np.array([float(sp.diff(e, v).subs(dict(zip(B, seed)))) for v in B])
        if np.linalg.matrix_rank(np.array(grads + [g]), 1e-9) > len(grads):
            keep.append(t)
            grads.append(g)
    return keep


# ------------------------------------------------------------------------------------------------------------ the forms
def edge_forms(seed, hull_tol):
    """The edge orbits at the seed's vertex x (vertex 0): each as its integer matrix Q (q = beta Q beta^T)."""
    V5, V, faces, cells = G.polytope(seed, hull_tol)
    x = G.x5(seed)
    assert np.abs(V5[0] - x).max() < 1e-12
    labels = F.vertex_labels(seed)
    Qs = {}
    for e in hull_edges(faces):
        e = tuple(e)
        if 0 not in e:
            continue
        w = e[1] if e[0] == 0 else e[0]
        s, p = labels[w]
        M = W5I - s * W5I[:, list(p)]
        Q = M @ M.T
        Qs[tuple(Q.ravel())] = Q
    return list(Qs.values())


def sign_conditions(seed):
    """The seed's forms that are not zero there, with their signs: (coefficients, sign)."""
    out = []
    for co, s in F.region_conditions(seed).items():
        v = F.evaluate(co, seed)[0]
        scale = np.abs(np.asarray(co, float)).sum()
        if abs(v) > 1e-9 * scale:
            out.append((np.asarray(co, float) / scale, int(np.sign(v)), co))
    return out


def same_shape(b, seed, key0, hull_tol):
    try:
        sg, k = G.label(b, hull_tol)
    except Exception:
        return False
    return k == key0 or (k is not None and G.same_polytope(b, seed))


# ------------------------------------------------------------------------------------------------------------- optimise
# (The chamber (and its fold) is only where seeds are listed: any point x gives the group's orbit of x, and the sign
#  conditions and the arrangement key already keep the optimiser on the shape. So by default it may cross the mirrors
#  and the fold: where a mirror is a true boundary (its reflection normalises the group) the far side is the mirror image
#  and R is symmetric there; where it is a seam (oxitic, ixitic sheets; icopyritic's fold; a face shape carried across the
#  fold onto another face) the shape continues there and so may its optimum (as sabtutic's did). The shape's own locus
#  (the zero betas of a mirror-face shape, a wall's surface) is still kept.)
CROSS_MIRRORS = True


def in_domain(B, eps=0.0):
    return True if CROSS_MIRRORS else bool(G.in_domain(B, eps)[0])


def optimise(shape):
    t0 = time.time()
    seed = np.asarray(shape["seed"], float)
    seed = seed / seed.sum()
    tol = shape["hull_tol"]
    key0 = G.label(seed, tol)[1]
    res = {"name": shape["name"], "kind": shape["kind"], "degrees": shape["degrees"], "locus": shape["locus"],
           "start": seed.tolist()}
    Qs = edge_forms(seed, tol)
    q = lambda b: np.array([b @ Q @ b for Q in Qs])
    R0 = float(np.sqrt(q(seed).max() / q(seed).min()))
    res["start_R"] = R0
    if shape["degrees"] == 0:
        res.update({"status": "point (no freedom)", "best": seed.tolist(), "R": R0, "off_seed": seed.tolist()})
        return res
    if shape["degrees"] >= 3 and CROSS_MIRRORS and seed.min() < 1e-12:
        seed = seed + 1e-4 * (seed < 1e-12)                          # (a region seed on a mirror: start just off it)
        seed = seed / seed.sum()
    zero = [] if shape.get("_off_mirrors") or shape.get("exact_locus") else [i for i in range(4) if seed[i] < 1e-12]   # (on a mirror: stays there)
    free = [i for i in range(4) if i not in zero]
    # (locus equations not already met by the mirrors' zeros)
    loc = [sp.sympify(t) for t in shape["locus"]]
    loc = [e for e in loc if sp.expand(e.subs({B[i]: 0 for i in zero})) != 0]
    loc_f = [sp.lambdify(B, e, "numpy") for e in loc]
    loc_g = [[sp.lambdify(B, sp.diff(e, v), "numpy") for v in B] for e in loc]
    # (only independent equations: a seed can lie on many wall surfaces at once, all tangent there (ixoic_wall_110 on 23,
    #  of gradient rank 1); SLSQP then has more equalities than unknowns: it refuses ("more equality constraints than
    #  independent variables", so no progress), and with many (23 for 5 unknowns) scipy's SLSQP corrupts memory and
    #  the process dies. Kept: a set of equations of full rank at the seed, those whose surface keeps the shape for a
    #  small step along it first.)
    if loc and not shape.get("exact_locus"):         # (exact equations given (ixoic_line_equations.json): used as they are)
        def grad(i):
            g = np.array([gi(*seed) for gi in loc_g[i]], float)
            g[zero] = 0
            return g / (np.linalg.norm(g) or 1.0)

        def keeps(i):
            rng_ = np.random.default_rng(5)
            for _ in range(3):
                d = rng_.normal(size=4)
                d[zero] = 0
                d -= (d @ grad(i)) * grad(i)
                p = project(seed + 1e-3 * d / np.linalg.norm(d) * seed[seed > 1e-12].min(), [loc_f[i]], [loc_g[i]], zero)
                if not same_shape(p, seed, key0, tol):
                    return False
            return True
        # (the equations the shape needs, found by trying: none (a seed on mirrors whose shape spans them: a line on the
        #  simplex's edge, bitutid), one surface (a wall; or a wall's seed on a mirror, where the shape is a curve in it:
        #  ixoic_wall_03), or a pair (a line: a seed near a point where many surfaces cross (gypsobted: 27 within 1e-7)
        #  has more than two nearly tangent ones that pass a rank test, and with them the line is pinned to a point);
        #  else the first independent ones, at most 3 - degrees - zeros)
        def keeps0():
            rng_ = np.random.default_rng(7)
            for _ in range(3):
                d = rng_.normal(size=4)
                d[zero] = 0
                for sgn in (1, -1):
                    p = seed + sgn * 1e-3 * d / np.linalg.norm(d) * seed[seed > 1e-12].min()
                    if not same_shape(p / p.sum(), seed, key0, tol):
                        return False
            return True

        def keeps2(i, j):
            Gm = np.array([grad(i), grad(j), seed / np.linalg.norm(seed)])
            Gm[:, zero] = 0
            if np.linalg.matrix_rank(Gm[:2], 1e-6) < 2:
                return False
            ns = np.linalg.svd(np.vstack([Gm, np.eye(4)[zero]]))[2][-1]
            for sgn in (1, -1):
                for h in (1e-3, 1e-4):
                    p = project(seed + sgn * h * ns * seed[seed > 1e-12].min(), [loc_f[i], loc_f[j]], [loc_g[i], loc_g[j]], zero)
                    if not same_shape(p, seed, key0, tol):
                        break
                else:
                    continue
                return False
            return True
        pick = None
        if len(zero) >= 1 and keeps0():
            pick, how = [], "none needed (the shape spans its mirrors there)"
        if pick is None:
            one = next((i for i in range(len(loc)) if keeps(i)), None)
            if one is not None:
                pick, how = [one], "one surface"
        if pick is None and len(zero) == 0 and len(loc) >= 2:
            pq = next(((i, j) for i in range(len(loc)) for j in range(i + 1, len(loc)) if keeps2(i, j)), None)
            if pq is not None:
                pick, how = list(pq), "the pair whose intersection keeps the shape"
        if pick is None:
            need = max(1, 3 - shape["degrees"] - len(zero))
            pick, how = [], "independent at the seed (no choice kept the shape)"
            for i in range(len(loc)):
                if len(pick) < need and np.linalg.matrix_rank(np.array([grad(j) for j in pick + [i]]), 1e-6) == len(pick) + 1:
                    pick.append(i)
        if len(pick) < len(loc):
            res["locus_used"] = f"{len(pick)} of {len(loc)} locus equations: {how}"
        loc, loc_f, loc_g = [loc[i] for i in pick], [loc_f[i] for i in pick], [loc_g[i] for i in pick]
    conds = sign_conditions(seed)

    def full(z):
        b = np.zeros(4)
        b[free] = z[:len(free)]
        return b
    # (SLSQP on z = (free betas, t): min t; t - q >= 0; q - 1 >= 0; s * form >= 0; locus = 0; domain)
    s0 = seed / np.sqrt(q(seed).min())
    z0 = np.concatenate([s0[free], [q(s0).max()]])
    nf = len(free)
    cons = [{"type": "ineq", "fun": lambda z: z[nf] - q(full(z))},
            {"type": "ineq", "fun": lambda z: q(full(z)) - 1.0},
            {"type": "ineq", "fun": (lambda z: np.array([z[:nf].sum()])) if CROSS_MIRRORS else
             (lambda z: np.concatenate([z[:nf], [full(z)[0] - full(z)[3]] if (0 in free and getattr(G, "FOLD", True)) else []]))}]
    condf = None
    if conds:
        C = np.array([c[0] for c in conds])
        Sg = np.array([c[1] for c in conds], float)
        Mx = np.array(F.MONS)

        def condf(z):
            b = full(z)
            return Sg * (np.prod(b[None, :] ** Mx, axis=1) @ C.T) / (b.sum() ** 4)
        cons.append({"type": "ineq", "fun": condf})
    deg = [sp.Poly(e, *B).total_degree() for e in loc]
    if loc:
        cons.append({"type": "eq", "fun": lambda z: np.array([f(*full(z)) / full(z).sum() ** d for f, d in zip(loc_f, deg)])})
    def feasible(z):
        ok = all((np.atleast_1d(c["fun"](z)) >= -1e-7).all() if c["type"] == "ineq" else
                 (np.abs(np.atleast_1d(c["fun"](z))) <= 1e-7).all() for c in cons)
        if not ok:
            return False
        bb = full(z)
        return bb.sum() > 0 and in_domain((bb / bb.sum())[None], 1e-12)
    # (several starts: the seed, and small steps from it along the locus inside the shape; the best feasible result
    #  that is no worse than the seed; else the seed itself)
    rng = np.random.default_rng(3)
    starts = [seed]
    for _ in range(6):
        d = rng.normal(size=4)
        d[zero] = 0
        p = project(seed + 0.02 * d / np.linalg.norm(d) * seed[seed > 1e-12].min(), loc_f, loc_g, zero)
        if in_domain(p[None]) and same_shape(p, seed, key0, tol):
            starts.append(p)
    for p in shape.get("extra_starts", []):     # (given starts elsewhere on the locus: an earlier best, which a line's
        p = np.asarray(p, float)                #  local search from the seed can miss by going the other way)
        p = project(p / p.sum(), loc_f, loc_g, zero)
        if in_domain(p[None]) and same_shape(p, seed, key0, tol):
            starts.append(p)
    best, msg = (z0, "start"), "start"
    bestR = R0
    outside = []
    for p in starts:
        p = p / np.sqrt(q(p).min())
        zp = np.concatenate([p[free], [q(p).max()]])
        r = minimize(lambda z: z[nf], zp, method="SLSQP", constraints=cons, options={"ftol": 1e-15, "maxiter": 2000})
        bb = full(r.x)
        if bb.sum() <= 0 or not feasible(r.x):
            continue
        bb = bb / bb.sum()
        Rb = float(np.sqrt(q(bb).max() / q(bb).min()))
        if Rb < bestR - 1e-15 and (same_shape(bb, seed, key0, tol) or
                                   (conds and min(condf(np.concatenate([bb[free], [0]]))) < 1e-7)):
            best, bestR, msg = (r.x, "slsqp"), Rb, r.message
        elif Rb < bestR - 1e-15:
            outside.append((p / p.sum(), bb))
    # (a result that leaves the shape, where none of the shape's sign conditions bounds it (a wall on a mirror has none
    #  there: ixoic_wall_03): the last point still the shape on the way from its start, if R is lower there)
    edge_bisect = False
    if msg == "start":
        for p, bb in outside:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                m = (lo + hi) / 2
                if same_shape(project((1 - m) * p + m * bb, loc_f, loc_g, zero), seed, key0, tol):
                    lo = m
                else:
                    hi = m
            pe = project((1 - lo * 0.999) * p + lo * 0.999 * bb, loc_f, loc_g, zero)
            Re = float(np.sqrt(q(pe).max() / q(pe).min()))
            if Re < bestR - 1e-12 and same_shape(pe, seed, key0, tol):
                pe = pe / np.sqrt(q(pe).min())
                best, bestR, msg, edge_bisect = (np.concatenate([pe[free], [q(pe).max()]]), "edge"), Re, "edge (bisection)", True
    b = full(best[0])
    b = b / b.sum()
    r = type("R", (), {"message": msg})
    qs = q(b)
    R = float(np.sqrt(qs.max() / qs.min()))
    active_conds = [i for i, v in enumerate(condf(np.concatenate([b[free], [0]]))) if v < 1e-9] if conds else []
    res["numeric"] = {"best": b.tolist(), "R": R, "slsqp": r.message, "active_sign_conditions": len(active_conds)}
    # (polish at 40 digits: equal longest, equal shortest, active conditions, locus, Lagrange)
    pb, polished = polish(b, Qs, loc, zero, [conds[i] for i in active_conds])
    if polished is not None:
        b2 = np.array([float(v) for v in pb])
        if np.abs(b2 - b).max() < 1e-6:
            b = b2
            res["exact_digits"] = 40
            res["best_40_digits"] = [mp.nstr(v, 40) for v in pb]
            res["equations"] = polished
    qs = q(b)
    R = float(np.sqrt(qs.max() / qs.min()))
    on_edge = bool(active_conds) or edge_bisect
    inside = same_shape(b, seed, key0, tol)
    off = b
    if not inside or on_edge:
        # (the last point still the shape on the way from the start: a seed just inside)
        lo, hi = 0.0, 1.0
        for _ in range(50):
            m = (lo + hi) / 2
            p = (1 - m) * seed + m * b
            p = project(p, loc_f, loc_g, zero)
            if same_shape(p, seed, key0, tol):
                lo = m
            else:
                hi = m
        off = project((1 - lo * 0.999) * seed + lo * 0.999 * b, loc_f, loc_g, zero)
        Rof = float(np.sqrt(q(off).max() / q(off).min()))
        if Rof > R0 - 1e-9 and R < R0 - 1e-9:
            # (the straight way from the seed leaves a curved shape at once (bitutid): points just back from the
            #  optimum toward the seed, onto the locus, the nearest one still the shape)
            for t in np.geomspace(1e-7, 0.5, 40):
                p = project((1 - t) * b + t * seed, loc_f, loc_g, zero)
                if same_shape(p, seed, key0, tol) and float(np.sqrt(q(p).max() / q(p).min())) < R0 - 1e-9:
                    off = p
                    break
    ring = ring_check(b, q, loc_f, loc_g, zero, R) if inside and not on_edge else None
    fam = None
    if inside and not on_edge and R0 >= 1 + 1e-12 and R < R0 - 1e-12:
        try:
            fam = flat_family(b, Qs, loc_f, loc_g, zero, inside=lambda p: same_shape(p, seed, key0, tol))
        except Exception:
            fam = None
    if R0 < 1 + 1e-12:
        inside, on_edge, ring = True, False, None
        status = "uniform: every edge the same length (R = 1), the seed kept"
    elif R >= R0 - 1e-12:
        inside, on_edge, ring = True, False, None
        status = "no progress: the optimiser found no feasible step from the seed (seed kept)"
    else:
        status = None
    res.update({"best": b.tolist(), "R": R, "orbits": len(Qs),
                "status": status or (("minimum inside the shape" + (flat_text(fam) or (" (not unique: R is flat along the locus there)" if ring and ring["flat_directions"] else "")))
                           if inside and not on_edge else
                           "infimum on the shape's edge (a sign condition is active): not attained" if not edge_bisect else
                           "lower R on the shape's edge (found by bisection toward a lower R outside the shape; not one of its sign conditions)"),
                "ring_check_rises": ring, "flat_family": fam, "off_seed": np.asarray(off).tolist(), "off_R": float(np.sqrt(q(off).max() / q(off).min())),
                "seconds": round(time.time() - t0, 1)})
    # (a seed on mirrors whose shape crosses them (bitutid, potbatid: lines through the simplex's edge): with its zero
    #  betas kept zero it cannot move; again with them free, its surfaces through the seed as the locus)
    if res["status"].startswith("no progress") and zero and shape["kind"] != "region" and not shape.get("_off_mirrors"):
        r2 = optimise({**shape, "_off_mirrors": True})
        if r2["R"] < R - 1e-12:
            r2["status"] += " (its zero betas left free: the shape crosses its mirrors)"
            return r2
    # (last: SLSQP found no feasible step (it can run off to points far outside the constraints: ixoic_region_106): a
    #  direct search from the seed along the shape's tangent directions, each step kept only if the shape is the same
    #  and R lower; a local best, not an exact minimum)
    if res["status"].startswith("no progress") and not shape.get("_off_mirrors"):
        rows = [grad_at(f_g, seed, zero) for f_g in loc_g] + [seed / np.linalg.norm(seed)] + list(np.eye(4)[zero])
        basis = np.linalg.svd(np.array(rows))[2][len(rows) if len(rows) < 4 else 4:] if len(rows) < 4 else np.zeros((0, 4))
        basis = [v for v in basis] + [-v for v in basis]
        Rq = lambda p: float(np.sqrt(q(p).max() / q(p).min()))
        x, Rx, h, sc, evals = seed.copy(), R0, 0.05, seed[seed > 1e-12].min(), 0
        while h > 1e-7 and evals < 200 and basis:
            moved = False
            for v in basis:
                p = project(x + h * sc * v, loc_f, loc_g, zero)
                evals += 1
                Rp = Rq(p)
                if Rp < Rx - 1e-12 and same_shape(p, seed, key0, tol):
                    x, Rx, moved = p, Rp, True
                    break
            if not moved:
                h /= 2
        if Rx < R0 - 1e-12:
            res.update({"best": x.tolist(), "R": Rx, "off_seed": x.tolist(), "off_R": Rx,
                        "status": "lower R by a direct search inside the shape (SLSQP found no feasible step): a local best, "
                                  "not an exact minimum", "direct_search_evals": evals})
    return res


def grad_at(g, p, zero):
    v = np.array([gi(*p) for gi in g], float)
    v[zero] = 0
    return v / (np.linalg.norm(v) or 1.0)


def project(p, loc_f, loc_g, zero):
    p = np.array(p, float)
    p[zero] = 0
    for _ in range(50):
        if not loc_f:
            break
        f = np.array([fi(*p) for fi in loc_f])
        J = np.array([[gi(*p) for gi in g] for g in loc_g])
        J[:, zero] = 0
        step = np.linalg.lstsq(J, f, rcond=None)[0]
        p = p - step
        if np.abs(step).max() < 1e-16:
            break
    return p / p.sum()


def ring_check(b, q, loc_f, loc_g, zero, R):
    """Does R rise at every point of a ring of small steps round b, on the locus?"""
    rng = np.random.default_rng(0)
    worse = flat = 0
    for _ in range(40):
        d = rng.normal(size=4)
        d[zero] = 0
        d -= d.mean()
        p = project(b + 1e-5 * d / np.linalg.norm(d), loc_f, loc_g, zero)
        if not in_domain(p[None]):
            continue
        qs = q(p)
        Rp = np.sqrt(qs.max() / qs.min())
        if Rp < R - 1e-13:
            worse += 1
        elif Rp < R + 1e-11:
            flat += 1
    return {"rises": worse == 0, "flat_directions": flat > 0}


def flat_family(b, Qs, loc_f, loc_g, zero, inside=None, step=1e-3, max_steps=6000):
    """Is the minimum at b one of a family of equally even seeds? The ring check's random steps find a flat direction
    on a line, but on a wall or in a region the flat set is a curve (or more) through b, which random directions miss
    (tetbotid, petbotid: R stays 1+sqrt3/3, 1+sqrt2/2 while one edge runs between the shortest and the longest). Here:
    the directions along which every longest and every shortest edge keep their ratios to first order (on the locus,
    the mirrors kept), each then followed with Newton steps that hold those ratios exactly, while the other edges stay
    strictly between and the shape is the same (inside(p)). Returns None (unique) or {"dimension": k, "free_edges":
    [[lo, hi] per edge orbit not at either end, as a multiple of the shortest edge, over the followed family]}.
    A followed set whose free edges change by under 0.1 percent counts as unique (see the end)."""
    b = np.asarray(b, float)
    b = b / b.sum()
    Qs = [np.asarray(Q, float) for Q in Qs]
    q = lambda p: np.array([p @ Q @ p for Q in Qs])
    q0 = q(b)
    hi, lo = q0.max(), q0.min()
    if hi - lo < 1e-12 * hi:
        return None
    L = [i for i in range(len(Qs)) if q0[i] > hi * (1 - 1e-8)]
    S = [i for i in range(len(Qs)) if q0[i] < lo * (1 + 1e-8)]
    act = L + S
    rest = [i for i in range(len(Qs)) if i not in act]
    target = {i: q0[i] / q0[S[0]] for i in act}
    target.update({i: hi / lo for i in L})
    target.update({i: 1.0 for i in S})

    def eqs(p):
        f = [p.sum() - 1] + [p[k] for k in zero] + [fi(*p) for fi in loc_f]
        f += [(p @ Qs[i] @ p) - target[i] * (p @ Qs[S[0]] @ p) for i in act if i != S[0]]
        J = [np.ones(4)] + [np.eye(4)[k] for k in zero] + [np.array([gi(*p) for gi in g], float) for g in loc_g]
        J += [2 * Qs[i] @ p - target[i] * 2 * Qs[S[0]] @ p for i in act if i != S[0]]
        return np.array(f, float), np.array(J, float)

    def tangent(p):
        _, J = eqs(p)
        u, s, vt = np.linalg.svd(J)
        rank = int((s > 1e-9 * max(s.max(), 1.0)).sum())
        return vt[rank:]

    def correct(p):
        for _ in range(40):
            f, J = eqs(p)
            if np.abs(f).max() < 1e-14:
                return p
            p = p - np.linalg.lstsq(J, f, rcond=None)[0]
        f, _ = eqs(p)
        return p if np.abs(f).max() < 1e-12 else None

    def good(p):
        if p is None or p.min() < -1e-15 or (inside is not None and not inside(p)):
            return False
        qs = q(p)
        if any(qs[i] >= qs[L[0]] * (1 - 1e-10) or qs[i] <= qs[S[0]] * (1 + 1e-10) for i in rest):
            return False
        return abs(np.sqrt(qs.max() / qs.min()) - np.sqrt(hi / lo)) < 1e-9 * np.sqrt(hi / lo)

    T = tangent(b)
    if not len(T):
        return None
    span = {i: [q0[i] / lo, q0[i] / lo] for i in rest}
    moved, far = False, 0.0
    for d0 in T:
        for sgn in (1, -1):
            p, d, h = b.copy(), sgn * d0, step
            for _ in range(max_steps):
                p2 = correct(p + h * d)
                if not good(p2):
                    if h < 1e-10:                        # (the family's end, to about 1e-10)
                        break
                    h /= 2
                    continue
                T2 = tangent(p2)
                if not len(T2):
                    break
                d2 = T2.T @ (T2 @ (p2 - p))
                if np.linalg.norm(d2) < 1e-15:
                    break
                d, p, moved = d2 / np.linalg.norm(d2), p2, True
                far = max(far, float(np.abs(p - b).max()))
                qs = q(p) / q(p)[S[0]]
                for i in rest:
                    span[i] = [min(span[i][0], qs[i]), max(span[i][1], qs[i])]
            if len(T) > 1:
                break
    # At a smooth isolated minimum the first-order test always finds a direction (R's gradient is tied to the
    # constraints there), and R only grows at second order along it, so Newton steps of ~1e-6 pass the 1e-9 test and
    # the walk creeps (ixoic lines and slivers: the free edges change by < 1e-5). A real family changes them visibly
    # (tetbotid, petbotid, ixoic_wall_09: by 10 to 60 percent); with no free edge, it must move 1e-3 in beta.
    width = max(((np.sqrt(c) - np.sqrt(a)) / np.sqrt(a) for a, c in span.values()), default=None)
    if not moved or (width < 1e-3 if width is not None else far < 1e-3):
        return None
    return {"dimension": len(T), "free_edges": [[float(np.sqrt(a)), float(np.sqrt(c))] for a, c in span.values()]}


def flat_text(fam):
    """The status note for a family of minima."""
    if not fam:
        return ""
    k = fam["dimension"]
    s = "; ".join(f"{a:.6g} to {c:.6g}" for a, c in fam["free_edges"])
    return (f" (not unique: a {k}-parameter family of equally even seeds" +
            (f"; the free edge{'s' if len(fam['free_edges']) > 1 else ''} run{'' if len(fam['free_edges']) > 1 else 's'} "
             f"from {s} times the shortest edge" if fam["free_edges"] else "") + ")")


def polish(b, Qs, loc, zero, active):
    """Newton at 40 digits on: the active orbits equal (longest, shortest), the locus, the mirrors, the active sign
    conditions, beta summing to 1, and (with freedom left) the Lagrange condition."""
    qs = np.array([b @ Q @ b for Q in Qs])
    L = [i for i in range(len(Qs)) if qs[i] > qs.max() * (1 - 1e-7)]
    S = [i for i in range(len(Qs)) if qs[i] < qs.min() * (1 + 1e-7)]
    bv = sp.Matrix(B)
    qe = [sp.expand((bv.T * sp.Matrix(Qs[i]) * bv)[0]) for i in range(len(Qs))]
    cons = [qe[i] - qe[L[0]] for i in L[1:]] + [qe[i] - qe[S[0]] for i in S[1:]] + list(loc) + [B[i] for i in zero]
    cons += [F.poly(c[2]) for c in active]
    # (independent constraints only)
    keep, grads = [], []
    for c in cons:
        g = np.array([float(sp.diff(c, v).subs(dict(zip(B, b)))) for v in B] + [1.0]) if c.free_symbols else None
        if g is None:
            continue
        gg = g[:4] - g[:4].mean()
        if np.linalg.matrix_rank(np.array(grads + [gg]), 1e-7) > len(grads):
            keep.append(c)
            grads.append(gg)
    n = len(keep)
    if n > 3:
        return None, None
    lam = sp.symbols(f"l0:{n}") if n else ()
    mu = sp.Symbol("mu")
    phi = sp.log(qe[L[0]]) - sp.log(qe[S[0]])
    if n == 3:
        eqs = keep + [sum(B) - 1]
        unknowns = list(B)
        start = list(b)
    else:
        eqs = [sp.diff(phi, v) - sum(l * sp.diff(c, v) for l, c in zip(lam, keep)) - mu for v in B] + keep + [sum(B) - 1]
        unknowns = list(B) + list(lam) + [mu]
        # (multipliers from least squares at b)
        gphi = np.array([float(sp.diff(phi, v).subs(dict(zip(B, b)))) for v in B])
        A = np.array([[float(sp.diff(c, v).subs(dict(zip(B, b)))) for c in keep] + [1.0] for v in B])
        sol = np.linalg.lstsq(A, gphi, rcond=None)[0]
        start = list(b) + list(sol)
    fn = sp.lambdify(unknowns, eqs, "mpmath")
    try:
        x = mp.findroot(lambda *u: fn(*u), [mp.mpf(v) for v in start], tol=mp.mpf(10) ** -35, maxsteps=100)
    except Exception:
        return None, None
    x = [x[i] for i in range(len(unknowns))] if hasattr(x, "rows") else [x]
    return x[:4], [str(e) for e in keep]


# --------------------------------------------------------------------------------------------------------------- main
def add_prior(shapes, path):
    """Each shape's earlier result (by name), to start from too and to keep where it is lower (optimise_best). The
    earlier file is the curated list: a shape removed from it by hand (kidecaic new_region_11, a point of wall 15) is
    not run again, and one added by hand (kidecaic new_wall_12, from the closure check) is run from its saved row."""
    try:
        old = {r["name"]: r for r in json.load(open(path))["shapes"]}
    except (FileNotFoundError, KeyError):
        return
    made = {s["name"] for s in shapes}
    shapes[:] = [s for s in shapes if s["name"] in old] + [
        {"name": n, "kind": r["kind"], "degrees": int(r["degrees"]), "seed": r["start"], "locus": r["locus"],
         "hull_tol": 1e-9 if r["kind"] in ("region", "line", "point") else 1e-7}
        for n, r in old.items() if n not in made]
    shapes.sort(key=lambda s: list(old).index(s["name"]))
    for s in shapes:
        r = old.get(s["name"])
        if r:
            s["prior"] = {k: r.get(k) for k in ("best", "R", "status", "off_seed", "off_R")}
            s["extra_starts"] = [x for x in (r.get("best"), r.get("off_seed")) if x is not None]


def main():
    os.makedirs(OFF_DIR, exist_ok=True)
    shapes = decaic_shapes() if G.SUB == "full" else snub_shapes()
    add_prior(shapes, G.fname("optimized_seeds"))
    with Pool(4) as pool:
        R = pool.map(optimise_best, shapes, chunksize=1)
    for s, r in zip(shapes, R):
        b = np.asarray(r["off_seed"], float)
        _, V, faces, cells = G.polytope(b, s["hull_tol"])
        name = f"{r['name']}_{len(V)}v_{len(cells)}c_opt"
        open(os.path.join(OFF_DIR, name + ".off"), "w").write(to_4off(V, faces, cells))
        r["off"] = os.path.relpath(os.path.join(OFF_DIR, name + ".off"), ROOT)
        r["vertices"], r["cells"] = len(V), len(cells)
        r["seed_vector"] = (G.x5(b) / np.abs(G.x5(b)).max()).tolist()
        print(f"{r['name']:34} {r['kind']:6} R {r['start_R']:.6f} -> {r['R']:.9f}  {r['status'][:40]:40} "
              f"exact {r.get('exact_digits', '-')}  beta {np.round(r['best'], 9).tolist()}", flush=True)
    json.dump({"_about": __doc__.strip().split("\n\n")[0], "shapes": R}, open(G.fname("optimized_seeds"), "w"), indent=1)


if __name__ == "__main__":
    main()
