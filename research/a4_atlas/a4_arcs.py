"""The exact curves of a4_curves cut into arcs between their exact points, and traced (a4_arcs_<group>.pkl).

Every curve's known points (its crossings with the other surfaces and the mirrors, its singular points and its critical
points for the generic linear function L) cut it into arcs, and along each arc L is monotone (a critical point of L on
it would be known). So a level L = c strictly between two consecutive values of L at a curve's known points crosses
every arc spanning it: the curve's points on such levels (solved exactly, 30 digits, Singular) give at least one smooth
point inside every arc. From each, the curve is followed both ways (each step put back onto the curve's own equations by
Newton's method; the step never more than a third of the way to the nearest known point of the curve, so none is
passed) until it arrives at a known point (within 1e-10, where it ends on the exact point). An arc found from two
levels is kept once.

The result is the map's segments, in the form a4_faces / a4_merge / a4_walls read: points (each exact point once,
merged within 1e-12), segments with their ends, their traced points and every surface they lie on (the curve's).

    python a4_arcs.py kidecaic
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
import multiprocessing as mp
import subprocess

import numpy as np
import sympy as sp
from scipy import sparse
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
import a4_curves as AC  # noqa: E402
import a4_faces as A  # noqa: E402

B = sp.symbols("b1 b2 b3 b4")
LV = np.array([1.0, 0.0, 0.0, 1.0])               # (a4_curves.L)


def levels_of(cur):
    """Rational levels strictly between consecutive values of L at the curve's known points (and one each side)."""
    vals = sorted({round(float(np.dot(LV, np.array([float(v) for v in p["beta"]]))), 13) for p in cur["points"]})
    # (values within 1e-6 are one point's: copies of a point where many curves meet (see main) differ in L by 1e-11,
    #  and a level between them runs through the point itself)
    lv = [(a + b) / 2 for a, b in zip(vals, vals[1:]) if b - a > 1e-6]
    return [sp.Rational(round(v * 10 ** 12), 10 ** 12) for v in lv]


def level_points(cur, levels, digits=30):
    if not levels:
        return []
    body = ['LIB "solve.lib";', AC.ring(),
            AC.G_of(cur["ideal"]), "ideal J; int i; int k; def R;"]
    for c in levels:
        body.append(
            f'J = std(G + ideal({AC.L}-({c})*(b1+b2+b3+b4)) + ideal(b1+b2+b3+b4-1)); '
            f'if(dim(J)==0 && vdim(J)>0){{ R = solve(J, {digits}, 0, "nodisplay"); setring R; '
            f'for(i=1;i<=size(SOL);i++){{ string t="P"; for(k=1;k<={AC.NVAR};k++){{t=t+" "+string(SOL[i][k]);}} '
            f'print(t); }} kill R; setring r; def R; }}')
    try:
        out = AC.sing("\n".join(body), timeout=float(os.environ.get("A4_ARCS_SING_S", "90")))
    except subprocess.TimeoutExpired:
        return None
    pts = []
    for line in out.splitlines():
        if line.startswith("P "):
            z = [AC.parse_c(v) for v in line.split()[1:1 + AC.NVAR]]
            if not AC.keep(z):
                continue
            pts.append(np.array([v.real for v in z[:4]]))
    return pts


class Curve:
    def __init__(self, ideal):
        # (each generator as its terms: every monomial evaluated once from the powers of b, then the generators and
        #  their derivatives one sparse product each; on the largest ideals far faster than lambdified expressions)
        s_ = sp.Symbol("s")
        r2 = AC.ROOTVAL                                     # (the field's square root: sqrt2 or sqrt5)
        mons, F, J = {}, [], []
        ng = 0
        for g in ideal.split(","):
            P = sp.Poly(sp.sympify(g.replace("^", "**"), locals={"s": s_}), *B, s_)
            if all(e[:4] == (0, 0, 0, 0) for e in P.monoms()):
                continue                                    # (s^2 - 2: nothing once s is sqrt2)
            for e, c in P.terms():
                c = float(c) * r2 ** e[4]
                F.append((ng, mons.setdefault(e[:4], len(mons)), c))
                for k in range(4):
                    if e[k]:
                        d = list(e[:4]); d[k] -= 1
                        J.append((4 * ng + k, mons.setdefault(tuple(d), len(mons)), c * e[k]))
            ng += 1
        self.ng = ng
        self.E = np.array(list(mons), int).reshape(-1, 4)
        self.deg = int(self.E.max()) if len(self.E) else 0
        nm = len(self.E)
        mk = lambda T, n: sparse.csr_matrix(([t[2] for t in T], ([t[0] for t in T], [t[1] for t in T])), shape=(n, nm))
        self.A, self.D = mk(F, ng), mk(J, 4 * ng)

    def _mon(self, x):
        x = np.asarray(x, float)
        pw = x[None, ...] ** np.arange(self.deg + 1).reshape((-1,) + (1,) * x.ndim)   # (power, coordinate, ...)
        v = pw[self.E[:, 0], 0]
        for k in range(1, 4):
            v = v * pw[self.E[:, k], k]
        return v

    def f(self, x):
        """The generators at x (4,) or at points x (4, ...): one row each."""
        x = np.asarray(x, float)
        v = self._mon(x).reshape(len(self.E), -1)
        return (self.A @ v).reshape((self.ng,) + x.shape[1:])

    def F(self, x):
        return self.A @ self._mon(x)

    def Jac(self, x):
        return (self.D @ self._mon(x)).reshape(self.ng, 4)

    def tangent(self, x):
        M = np.vstack([self.Jac(x), np.ones(4)])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-300)
        t = np.linalg.svd(M)[2][-1]
        return t / np.linalg.norm(t)

    def correct(self, y, t, x0):
        """Newton onto the curve, in the plane through y across t."""
        for _ in range(30):
            r = np.concatenate([self.F(y), [y.sum() - 1, t @ (y - x0)]])
            M = np.vstack([self.Jac(y), np.ones(4), t])
            # (each row scaled to norm 1: a whole ideal's generators can carry coefficients near 1e32 (ixoic sheet 0,
            #  curve 142), which unscaled swamp the rows b1+b2+b3+b4 = 1 and the step's plane, Newton then drifting
            #  off the plane and every step but a tiny one refused)
            w = 1.0 / (np.linalg.norm(M, axis=1) + 1e-300)
            st = np.linalg.lstsq(M * w[:, None], r * w, rcond=None)[0]
            y = y - st
            if np.abs(st).max() < 1e-15:
                break
        ok = np.abs(self.F(y)).max() < 1e-12 * max(1.0, np.abs(self.Jac(y)).max()) and abs(y.sum() - 1) < 1e-13
        return y, ok


def level_points_numeric(C, levels, n=300):
    """The curve's points on each level found numerically, where Singular takes too long on the curve's ideal:
    local minima of the residual on a grid of the level's plane, put onto the curve by Newton's method. (Only
    seeds of the traces: every arc still runs between the curve's exact points.)"""
    pts = []
    for c in levels:
        c = float(c)
        tn = LV - c                                         # (the level: tn . b = 0, with b1+b2+b3+b4 = 1)
        M = np.vstack([np.ones(4), tn])
        p0 = np.linalg.lstsq(M, np.array([1.0, 0.0]), rcond=None)[0]
        u, v = np.linalg.svd(M)[2][2:]
        g = np.linspace(-1.2, 1.2, n)
        U, V = np.meshgrid(g, g, indexing="ij")
        Y = p0[:, None, None] + u[:, None, None] * U + v[:, None, None] * V
        inside = Y.min(axis=0) >= -1e-3
        # (the polynomials evaluated only inside the simplex: most of the plane's grid lies outside it)
        Yi = Y[:, inside]
        with np.errstate(all="ignore"):
            Fv = [np.broadcast_to(np.asarray(f, float), Yi.shape[1:]) for f in C.f(Yi)]
        Ri = sum(np.abs(f) / (np.abs(f).max() + 1e-300) for f in Fv)
        R = np.full(U.shape, np.inf)
        R[inside] = np.where(np.isfinite(Ri), Ri, np.inf)
        loc = np.ones(U.shape, bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    loc &= R <= np.roll(np.roll(R, di, 0), dj, 1)
        loc[[0, -1], :] = loc[:, [0, -1]] = False
        found = []
        for i, j in zip(*np.nonzero(loc & np.isfinite(R))):
            y, ok = C.correct(Y[:, i, j].copy(), tn, p0)
            z = [complex(w) for w in y] + ([complex(AC.ROOTVAL)] if AC.NVAR == 5 else [])
            if ok and AC.keep(z) and all(np.linalg.norm(y - q) > 1e-9 for q in found):
                found.append(y)
        pts += found
    return pts


def follow(C, x, d, known, max_steps=200000):
    """From x along direction d to the known point it arrives at: (index, points) or (None, points, why)."""
    pts = [x.copy()]
    t = C.tangent(x)
    if t @ d < 0:
        t = -t
    # (arrival: within 1e-6 of a known point and a hundredth of its distance to the curve's next known point, so no
    #  other can be meant; near a point where many curves meet, Newton's method stalls a little short of it)
    if len(known) > 1:
        dd, _ = cKDTree(known).query(known, k=2)
        reach = np.minimum(1e-6, dd[:, 1] / 100)
    else:
        reach = np.full(len(known), 1e-6)
    for _ in range(max_steps):
        dist = np.linalg.norm(known - x, axis=1)
        j = int(np.argmin(dist))
        if dist[j] < max(1e-10, reach[j]) and len(pts) > 1:
            pts[-1] = known[j]
            return j, np.array(pts)
        # (ahead of us and close: aim straight at it once within reach)
        h = min(2e-3, dist[j] / 3) if dist[j] > 1e-10 else 2e-3
        h = max(h, 1e-13)
        for _try in range(30):
            y0 = x + h * t
            y, ok = C.correct(y0, t, y0)
            if ok and np.linalg.norm(y - x) < 3 * h:
                break
            h /= 2
        else:
            # (Newton fails just short of a singular point of the curve (branches meeting, the Jacobian's rank down):
            #  the arc ends there when that known point is within 1e-3, the trace has been closing on it, and no
            #  other known point is within ten times the gap; the gap is joined straight)
            if dist[j] < 1e-3 and len(pts) > 4:
                back = np.linalg.norm(np.asarray(pts[-5]) - known[j])
                others = np.delete(dist, j)
                if back > dist[j] and (len(others) == 0 or others.min() > 10 * dist[j]):
                    pts.append(known[j])
                    return j, np.array(pts)
            return None, np.array(pts), "Newton failed"
        tn = C.tangent(y)
        if tn @ t < 0:
            tn = -tn
        x, t = y, tn
        pts.append(x.copy())
        if x.min() < -1e-9:
            # (a curve meeting a face of the chamber nearly along it, at a known point of that face, dips a hair
            #  outside just short of the point (ixoic sheet 5, curve 66 at b4 = 0): it arrives there when the point
            #  lies on the chamber's boundary, within 1e-3, the trace has been closing on it, and no other known point
            #  is within ten times the gap; the gap is joined straight)
            dist = np.linalg.norm(known - x, axis=1)
            j = int(np.argmin(dist))
            if dist[j] < 1e-3 and known[j].min() < 1e-12 and len(pts) > 4:
                back = np.linalg.norm(np.asarray(pts[-5]) - known[j])
                others = np.delete(dist, j)
                if back > dist[j] and (len(others) == 0 or others.min() > 10 * dist[j]):
                    pts[-1] = known[j]
                    return j, np.array(pts)
            return None, np.array(pts), "left the chamber"
    return None, np.array(pts), "too many steps"


_BRUN = re.compile(r"b[1-4](?:\^\d+)?(?:\*b[1-4](?:\^\d+)?)*")


def _bdeg(g):
    """The largest degree in b of a run of b's (b1^2*b3, ...) in the generator's string."""
    return max((sum(int(e) if e else 1 for e in re.findall(r"b[1-4](?:\^(\d+))?", m))
                for m in _BRUN.findall(g)), default=0)


def is_line(cur):
    """The curve a line: two independent forms of degree 1 in b among its ideal's generators (over Q(sqrt2) the
    reduced basis, s a variable, holds such a line's quadrics without s too, as 2*b1^2 - 4*b1*b3 + b3^2)."""
    # (a generator holding a product of b's of degree 2 or more is not linear: skipped before sympy, which takes
    #  minutes over a whole ideal of 40 generators of degree 12 (ixoic). A run of b's joined by '*' counts at most
    #  its term's degree in b, so no linear generator is skipped)
    gs = [sp.expand(sp.sympify(g.replace("^", "**"), locals={"s": AC.ROOT})) for g in cur["ideal"].split(",")
          if _bdeg(g) <= 1]
    lin = [[float(sp.Poly(g, *B).coeff_monomial(b)) for b in B] for g in gs
           if g.free_symbols & set(B) and sp.Poly(g, *B).total_degree() == 1]
    return len(lin) >= 2 and np.linalg.matrix_rank(np.array(lin), tol=1e-9) >= 2


def arcs_of(c, cur, known_ids, Pts):
    if is_line(cur):
        # (a line: its arcs are the stretches between consecutive known points along it, exactly; no level needed,
        #  and L may be constant along it, as on the chamber's edges b1 = b4 = 0 and b2 = b3 = 0)
        P_ = np.array([Pts[i] for i in known_ids])
        if len(P_) < 2:
            return [], [], 0
        d = P_[np.argmax(np.linalg.norm(P_ - P_[0], axis=1))] - P_[0]
        order = np.argsort((P_ - P_[0]) @ d)
        out = []
        for a, b in zip(order, order[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(P_[b] - P_[a]) / 2e-3)) + 1)
            Q = P_[a] + np.linspace(0, 1, n)[:, None] * (P_[b] - P_[a])
            Q[0], Q[-1] = P_[a], P_[b]
            out.append({"curve": c, "ends": (known_ids[a], known_ids[b]), "pts": Q, "on": set(cur["on"])})
        return out, [], 0
    C = Curve(cur["ideal"])
    known = np.array([Pts[i] for i in known_ids])
    lv = levels_of(cur)
    seeds = level_points(cur, lv)
    if seeds is None:
        seeds = level_points_numeric(C, lv)
        print(f"  curve {c}: Singular too slow; {len(seeds)} level points found numerically", flush=True)
    out, bad = [], []
    for s in seeds:
        ends = []
        for sgn in (1.0, -1.0):
            r = follow(C, s, sgn * C.tangent(s), known)
            if r[0] is None:
                bad.append((c, r[2], s.tolist(), r[1][-1].tolist()))
                break
            ends.append(r)
        if len(ends) < 2:
            continue
        (ja, Qa), (jb, Qb) = ends
        Q = np.vstack([Qa[::-1], Qb[1:]])
        out.append({"curve": c, "ends": (known_ids[ja], known_ids[jb]), "pts": Q, "on": set(cur["on"])})
    if (bad or not out) and len(known_ids) >= 2 and SURFS is not None:
        # (level points not found, or a trace from one failing: the curve traced out of its own exact points
        #  instead, every branch at each followed to the next)
        out2, bad2, _ = arcs_from_points(c, cur, known_ids, Pts, SURFS)
        print(f"  curve {c}: traced from its {len(known_ids)} points ({len(bad)} level traces had failed): "
              f"{len(out2)} arcs, {len(bad2)} traces failed", flush=True)
        out, bad = out2, [b for b in bad2 if b[1] != "left the chamber"]
    elif AC.whole(cur["ideal"]) and "crit" in cur.get("degenerate", []) and len(known_ids) >= 2 and \
            SURFS is not None:
        # (a curve kept whole with L constant on one of its pieces (a line of the face b1 = 0 at b4 fixed, ixitic
        #  sheet 3): no level crosses that piece, so the levels found only its other pieces' arcs. It is traced out
        #  of its own exact points as well, and what both find is kept once (below))
        out2, bad2, _ = arcs_from_points(c, cur, known_ids, Pts, SURFS)
        out = out + out2
        bad = bad + [b for b in bad2 if b[1] != "left the chamber"]
    if not out and not bad and len(known_ids) >= 2:
        # (a curve with points in the domain and no arc through them: never left out silently)
        bad.append((c, "no arc found between its points", None, None))
    return out, bad, len(seeds)


_JOBS, _PTS = [], []
SURFS = None


def _load_written(path):
    """A written pickle, or its gzipped copy, or that copy split into parts <path>.gz.part0, .part1, ... (as kept in
    git where over GitHub's file limit)."""
    import gzip
    import io
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    if os.path.exists(path + ".gz"):
        return pickle.load(gzip.open(path + ".gz", "rb"))
    parts, k = [], 0
    while os.path.exists(f"{path}.gz.part{k}"):
        parts.append(open(f"{path}.gz.part{k}", "rb").read())
        k += 1
    return pickle.load(gzip.GzipFile(fileobj=io.BytesIO(b"".join(parts))))


def _on_curve(x, on, tol=1e-7):
    """Is x on the curve of surfaces on: each vanishing at x, to tol times its gradient's length (x's distance from
    it, near it)."""
    for k in on:
        f = SURFS[int(k)].f(x)
        g = np.linalg.norm(SURFS[int(k)].g(x))
        if abs(f) > tol * max(g, 1e-12):
            return False
    return True


def _job(i):
    c, cur, kid = _JOBS[i]
    try:
        return i, arcs_of(c, cur, kid, _PTS)
    except Exception as e:  # noqa: BLE001
        return i, ([], [(c, f"error {e}", None, None)], 0)


def main(group):
    global LV
    import exactspec
    SP = exactspec.get(group)
    AC.set_spec(SP)
    LV = SP.LV
    global SURFS
    import a4_exact as E
    SURFS = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    D = exactspec.load_curves(group)
    curves = D["curves"]
    only = os.environ.get("A4_ARCS_ONLY")
    cpath = DP(f"a4_arcs_{group}_cache.pkl")
    if os.environ.get("A4_ARCS_RECUT"):
        # (the stage after the traces run again on the sheet's written arcs: their cuts at the map's exact points,
        #  the further surfaces of curves kept whole, the arcs found twice. Each is the same on arcs already through
        #  it, so a fix there is applied without tracing the curves again (ixoic sheet 9's traces take over ten hours))
        X0 = _load_written(DP(f"a4_arcs_{group}.pkl"))
        print(f"  re-cut: {len(X0['segments'])} written arcs, {len(X0['points'])} exact points", flush=True)
        return _finish(group, D, curves, X0["points"], [dict(s_) for s_ in X0["segments"]], [], 0, None, cpath)
    # (every exact point once)
    allp, owner = [], []
    for c, cur in enumerate(curves):
        for p in cur["points"]:
            allp.append(np.array([float(v) for v in p["beta"]]))
            owner.append(c)
    P_ = np.array(allp)
    # (the same exact point comes from many pairs of curves: entries equal to 11 digits are one, then distinct
    #  representatives within 1e-6 of each other merged, the one found most often kept. Where many curves meet, the
    #  point is a root of high multiplicity, and a solve can stop up to 1e-6 from it with every equation below 1e-30
    #  (ixoic sheet 5: copies of (sqrt2/2, 0, 0, 1 - sqrt2/2) 1e-12 to 2e-10 from it); kept apart, the copies cut
    #  the arrival radius of a trace to 1e-13 and every trace into the point failed just short of it)
    keys = {}
    first = np.empty(len(P_), int)
    for i, x in enumerate(P_):
        first[i] = keys.setdefault(tuple(np.round(x, 11)), i)
    reps = sorted(set(first.tolist()))
    cnt = {}
    for f in first.tolist():
        cnt[f] = cnt.get(f, 0) + 1
    tree = cKDTree(P_[reps])
    rep = {r: r for r in reps}
    for a_, b_ in sorted(tree.query_pairs(1e-6)):
        a, b = reps[a_], reps[b_]
        while rep[a] != a:
            a = rep[a]
        while rep[b] != b:
            b = rep[b]
        if a != b:
            keep = min((a, b), key=lambda r: (-cnt[r], r))
            other = b if keep == a else a
            rep[other] = keep
            cnt[keep] += cnt[other]

    def r_(i):
        i = int(first[i])
        while rep[i] != i:
            i = rep[i]
        return i
    ids = sorted({r_(i) for i in range(len(P_))})
    pid = {i: n for n, i in enumerate(ids)}
    Pts = [P_[i] for i in ids]
    known_of = {}
    for i, c in enumerate(owner):
        known_of.setdefault(c, set()).add(pid[r_(i)])
    print(f"  {len(Pts)} exact points", flush=True)
    t0 = time.time()
    jobs = [(c, curves[c], sorted(known_of[c])) for c in sorted(known_of)]
    if only:
        jobs = [j for j in jobs if j[0] in {int(x) for x in only.split(",")}]

    global _JOBS, _PTS
    _JOBS, _PTS = jobs, Pts
    res = [None] * len(jobs)
    # (a cache of finished curves, one record appended per curve, so a run stopped part way (a container reset)
    #  resumes: ixoic sheet 9's arcs take over ten hours, and a reset once threw away eight of them. A record is used
    #  only when the sheet's exact points, which its point ids refer to, and the curve's own points are unchanged)
    import hashlib
    fp = hashlib.sha1(np.round(np.array(Pts), 12).tobytes()).hexdigest()
    cached = {}
    if os.path.exists(cpath) and not only:
        with open(cpath, "rb") as fh:
            while True:
                try:
                    f_, c_, k_, r_c = pickle.load(fh)
                except Exception:  # noqa: BLE001  (end of file, or a record cut short by a stop)
                    break
                if f_ == fp:
                    cached[(c_, tuple(k_))] = r_c
    todo = []
    for i, (c, cur, kid) in enumerate(jobs):
        if (c, tuple(kid)) in cached:
            res[i] = cached[(c, tuple(kid))]
        else:
            todo.append(i)
    if cached:
        print(f"  {len(jobs) - len(todo)} curves from the cache", flush=True)
    # (worker processes, forked with the curves in hand; the results put back in the curves' order)
    with mp.get_context("fork").Pool(int(os.environ.get("A4_ARCS_PROCS", "3"))) as pool, \
            open(cpath, "ab") as cache:
        for n, (i, r) in enumerate(pool.imap_unordered(_job, todo)):
            res[i] = r
            if not only:
                c, _, kid = jobs[i]
                pickle.dump((fp, c, tuple(kid), r), cache)
                cache.flush()
            if n % 25 == 0:
                print(f"  curve {n}/{len(todo)} done ({time.time() - t0:.0f}s)", flush=True)
    segs, bad, nseeds = [], [], 0
    for o, b, k in res:
        segs += o
        bad += b
        nseeds += k
    return _finish(group, D, curves, Pts, segs, bad, nseeds, only, cpath)


def _finish(group, D, curves, Pts, segs, bad, nseeds, only, cpath):
    """The traced arcs (segs) cut at the exact points they run through, the further surfaces of curves kept whole
    marked, arcs found twice kept once; written to a4_arcs_<group>.pkl."""
    # (an arc running through an exact point of the map is cut there: a curve's own points are where the surfaces
    #  cross it, and a curve kept whole (A4_WHOLE_PAIR) can lack a point of another curve sharing one of its pieces
    #  (ixitic sheet 3 kept whole: a line traced once whole by one curve and once in two by another, the cut point
    #  found only by the second). Every arc ends on exact points and passes through none; the halves are then the
    #  other curve's arcs, kept once below)
    from scipy.spatial import cKDTree as _KDT
    PA = np.array([np.asarray(q, float) for q in Pts])
    tP = _KDT(PA)
    cut_segs, ncut = [], 0
    for t_ in segs:
        Q = np.asarray(t_["pts"], float)
        # (all the arc's steps looked up at once, and every point it runs through found in one pass, then the arc
        #  cut at all of them in order along it: one query per step, and the halves searched again after each cut,
        #  took over an hour on ixoic sheet 5)
        H_ = np.linalg.norm(Q[1:] - Q[:-1], axis=1)
        SAG = np.maximum(1e-6, 0.05 * H_)
        near = tP.query_ball_point((Q[1:] + Q[:-1]) / 2, H_ / 2 + SAG)
        hits = {}
        for m in range(len(Q) - 1):                     # (segment m .. m+1, the end ones too)
            if not near[m]:
                continue
            A_, B_ = Q[m], Q[m + 1]
            h, sag = H_[m], SAG[m]
            for pi in near[m]:
                if pi in t_["ends"] or pi in hits or \
                        min(np.linalg.norm(PA[pi] - Q[0]), np.linalg.norm(PA[pi] - Q[-1])) <= 1e-6:
                    continue
                t0 = (PA[pi] - A_) @ (B_ - A_) / max(h * h, 1e-30)
                # (not beyond the arc's ends: within the sag of its first or last step, but past its end, is a point
                #  of the next arc along the curve. ixoic sheet 2's line b0 = 0 on surface 71 had its crossings with
                #  surfaces 68 and 16 3.8e-5 apart; the arc from the first onward was cut at the second, behind its
                #  start, and its halves ran back to it and then on over the first: the walk round surface 0 went up
                #  and down them, and a face there took in the arc of surface 16 beside it, reading two shapes)
                if (m == 0 and t0 < 0) or (m == len(Q) - 2 and t0 > 1):
                    continue
                tt = min(max(t0, 0.0), 1.0)
                d_ = np.linalg.norm(A_ + tt * (B_ - A_) - PA[pi])
                # (on the arc: on its traced chain to 1e-6, or beside it within the chain's sag between steps and
                #  on the arc's curve, its surfaces vanishing there. The sag passes 1e-6 where the steps are long: on
                #  ixoic sheet 5 a line on 48 surfaces was traced once whole by a round-5 curve and once in three by
                #  two others, its two cut points 1.7e-6 and 2.7e-6 from the whole arc's chain; uncut, the whole arc
                #  and the three were kept both, and every surface through the line had a face of no area between
                #  them, reading nothing. And the first and last steps were skipped)
                if d_ < 1e-6 or (d_ < sag and _on_curve(PA[pi], curves[t_["curve"]]["on"])):
                    # (its place along the arc's chain, unclamped: two points beside one step's end, both past it,
                    #  keep their order, and the arc's steps before it are those before that place)
                    hits[pi] = float(m + t0)
        if not hits:
            cut_segs.append(t_)
            continue
        ncut += len(hits)
        order = sorted(hits, key=lambda q: hits[q])
        start_i, start_p, prev = 0, None, t_["ends"][0]
        for pi in order:
            m = min(max(int(np.floor(hits[pi])), 0), len(Q) - 2)
            body = Q[start_i:m + 1]                     # (empty for a second point in the same step)
            piece = np.vstack(([start_p] if start_p is not None else []) + [body, PA[pi][None, :]]) \
                if start_p is not None else np.vstack([body, PA[pi][None, :]])
            cut_segs.append(dict(t_, ends=(prev, pi), pts=piece))
            start_i, start_p, prev = max(start_i, m + 1), PA[pi], pi
        cut_segs.append(dict(t_, ends=(prev, t_["ends"][1]), pts=np.vstack([start_p[None, :], Q[start_i:]])))
    if ncut:
        print(f"  {ncut} arcs cut at an exact point they ran through", flush=True)
    segs = cut_segs
    # (a curve kept whole (A4_WHOLE_PAIR: a hard pair's whole meeting, not split into irreducible curves) can have
    #  one of its pieces on a further surface: the curve step marks that surface degenerate on it (its crossing is a
    #  curve, not points) instead of listing it as the curve's own. Each arc of such a curve lies on that surface
    #  or meets it only in points: it lies on it when the surface vanishes at three of its traced points, to the
    #  trace's accuracy (a piece not on it meets it in finitely many points, never at three chosen ones), and then
    #  it is listed among the arc's own surfaces)
    #  (the test is made for all arcs of one curve at once, each surface's value and gradient evaluated on every
    #  probe in one array call: one call per point took hours on ixoic sheet 5, ~400000 arcs; the same test)
    added = 0
    by_curve = {}
    for s_ in segs:
        if any(str(t).isdigit() for t in curves[s_["curve"]].get("degenerate", [])):
            by_curve.setdefault(s_["curve"], []).append(s_)
    for c_, grp in by_curve.items():
        dk = [int(t) for t in curves[c_].get("degenerate", []) if str(t).isdigit()]
        P = np.array([[Q[len(Q) // 4], Q[len(Q) // 2], Q[3 * len(Q) // 4]]
                      for Q in (np.asarray(s_["pts"], float) for s_ in grp)])          # (arcs, 3 probes, 4)
        X = P.reshape(-1, 4).T
        m = X.shape[1]
        for k in dk:
            todo = [j for j, s_ in enumerate(grp) if k not in s_["on"]]
            if not todo:
                continue
            fv = np.broadcast_to(np.asarray(SURFS[k]._f(*X), float), (m,))
            gv = np.stack([np.broadcast_to(np.asarray(gi(*X), float), (m,)) for gi in SURFS[k]._g])
            ok = (np.abs(fv) <= 1e-8 * np.maximum(np.sqrt((gv * gv).sum(axis=0)), 1e-12)).reshape(-1, 3).all(axis=1)
            for j in todo:
                if ok[j]:
                    grp[j]["on"] = set(grp[j]["on"]) | {k}
                    added += 1
    if added:
        print(f"  {added} arcs of curves kept whole found on a further surface", flush=True)
    # (an arc found twice: kept once. From two levels of one curve, or from two curves whose ideals differ but share
    #  this real stretch: a pair decomposed by its shadows can give its curve with something more beside it outside
    #  the chamber, so the curve step's merge by ideal keeps both (ixitic sheet 6: 20 curves so, 63 arcs traced twice;
    #  the faces used one of each, so the map was not changed by it). Same ends and the same path: one arc, lying on
    #  every surface either lies on)
    #  (the arcs kept so far looked up by their ends: only arcs with the same ends can be the same arc, so the
    #  search is the same one, in the same order, without comparing every pair)
    keep, seen = [], {}
    for s in segs:
        Q = s["pts"]
        mid = Q[len(Q) // 2]
        dup = False
        ek = frozenset(s["ends"])
        for t in seen.get(ek, ()):
            # (the same arc traced twice: every point of one on the other, to the traced chains' sag)
            R = t["pts"]
            if all(A.poly_dist(Q[m], R) < 1e-5 for m in (len(Q) // 4, len(Q) // 2, 3 * len(Q) // 4)):
                dup = True
                if t["curve"] != s["curve"]:
                    t["on"] = sorted(set(t["on"]) | set(s["on"]))
                break
        if not dup:
            seen.setdefault(ek, []).append(s)
            keep.append(s)
    X = {"surfaces": D["surfaces"], "points": Pts, "segments": keep}
    if only:
        for b in bad:
            print("   ", b[0], b[1], *(("seed", np.round(b[2], 6).tolist(), "stopped at", np.round(b[3], 6).tolist())
                                    if b[2] is not None else ()))
        return bad
    pickle.dump(X, open(DP(f"a4_arcs_{group}.pkl"), "wb"))
    if not only and os.path.exists(cpath):
        os.remove(cpath)     # (the arcs are written: the cache is done with)
    print(f"{len(keep)} arcs ({len(segs) - len(keep)} found twice) from {nseeds} level points; "
          f"{len(bad)} traces failed")
    for b in bad[:20]:
        print("   ", b[0], b[1])



# ------------------------------------------------------------------------------------------------ arcs from the points
def branches_at(P2, p, r, n=400, rng=None):
    """The curve's points at distance r from its point p: where it crosses the small sphere round p (every branch
    leaving p, at a singular point too), each solved by Newton's method on the curve's two surfaces and the sphere from
    starts spread over the sphere; distinct ones kept."""
    import a4_exact as E
    rng = rng or np.random.default_rng(0)

    class Ball:
        def f(self, x):
            return float((x - p) @ (x - p) - r * r)

        def g(self, x):
            return 2 * (x - p)
    S = [P2[0], P2[1], Ball()]
    out = []
    for _ in range(n):
        d = rng.normal(size=4)
        d -= d.mean()
        d /= np.linalg.norm(d)
        y, ok = E.newton(p + r * d, S)
        if ok and abs(np.linalg.norm(y - p) - r) < r * 1e-6 and all(np.linalg.norm(y - q) > r * 1e-3 for q in out):
            out.append(y)
    return out


def arcs_from_points(c, cur, known_ids, Pts, surfs):
    """A curve's arcs traced out of its own exact points, with no level: round every one of its points the branches
    leaving it (branches_at), each followed on the curve's two surfaces (a complete intersection, well conditioned
    where the curve's whole ideal is not) to the next of its points; an arc kept where its points lie on the curve's
    whole ideal (the pair of surfaces can hold other curves too)."""
    import a4_exact as E
    a, b = sorted(cur["on"])[:2]
    P2 = [surfs[a], surfs[b]]
    Cw = Curve(cur["ideal"])

    class Pair:
        def F(self, x):
            return np.array([P2[0].f(x), P2[1].f(x)])

        def Jac(self, x):
            return np.vstack([P2[0].g(x), P2[1].g(x)])

        def tangent(self, x):
            return Curve.tangent(self, x)

        def correct(self, y, t, x0):
            return Curve.correct(self, y, t, x0)
    C2 = Pair()
    known = np.array([Pts[i] for i in known_ids])
    if len(known) < 2:
        return [], [], 0
    dd, _ = cKDTree(known).query(known, k=2)
    out, bad, seen = [], [], []
    for j, p in enumerate(known):
        r = min(1e-3, 0.3 * dd[j, 1])
        for q in branches_at(P2, p, r):
            if q.min() < -1e-12:
                continue                            # (a branch leaving the chamber)
            t = q - p
            t /= np.linalg.norm(t)
            res = follow(C2, q, t, known)
            if res[0] is None:
                bad.append((c, res[2], q.tolist(), res[1][-1].tolist()))
                continue
            k, Q = res
            Q = np.vstack([p, Q])
            m = Q[len(Q) // 2]
            on_whole = np.abs(Cw.F(m)).max() <= 1e-9 * max(1.0, np.abs(Cw.Jac(m)).max())
            if not on_whole:
                continue
            # (each arc is found from both its ends: kept once)
            # (two traces of one arc differ by their chords' sag, under 1e-5; distinct arcs between the same two
            #  points lie further apart than that at a quarter, half and three quarters of the way)
            if any(lo == min(j, k) and hi == max(j, k) and
                   max(A.poly_dist(Q[int(f * (len(Q) - 1))], R) for f in (0.25, 0.5, 0.75)) < 5e-5
                   for lo, hi, R in seen):
                continue
            seen.append((min(j, k), max(j, k), Q))
            out.append({"curve": c, "ends": (known_ids[j], known_ids[k]), "pts": Q, "on": set(cur["on"])})
    return out, bad, len(known)


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
