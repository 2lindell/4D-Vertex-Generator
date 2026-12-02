"""Loops that run against their surface, in a4_exactmap's faces: walking a surface's curve graph, each connected cluster
of curves also gives its outer loop, which runs the other way round (against the surface's normal) from every true
face. Such a loop is no face: one running along the domain's planes (chamber mirrors, beta1 = 0, beta4 = 0) is the
outer edge of the surface's patch, and dropped; one inside a true face of the same surface is that face's hole (its
arcs added to the face's cycle); else dropped. Face numbers are kept: a dropped loop
is marked "outer" (no face of the map), a face given a hole is marked "holes". A loop is taken for one only where it
runs against the surface and holds another face of the surface inside it (the turning of a strongly curved true face
can read the wrong way; it holds no other face).

    python a4_outerloops.py oxitic        (rewrites the exact map in place; then the seed solve re-reads the faces
                                           whose reading point moved)
"""
from __future__ import annotations

import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402
from a4_facepoint import _inside  # noqa: E402

E3 = np.linalg.svd(np.vstack([np.ones(4) / 2]))[2][1:]          # (a basis of the 3-space beta . 1 = const)


def main(group):
    import exactspec
    SP = exactspec.get(group)
    B = exactspec.B
    path = DP(f"a4_exactmap_{group}.pkl")
    X = pickle.load(open(path, "rb"))
    F = X["faces"]
    grads = {}

    def normal(k, x):
        if k not in grads:
            grads[k] = sp.lambdify([B], [sp.diff(SP.exprs[k], v) for v in B], "numpy")
        g = np.array(grads[k](x), float)
        g -= g.mean()
        n = E3 @ g
        return n / (np.linalg.norm(n) + 1e-300)

    def turn(f):
        """The loop's turning against its surface's normal, summed round it (+ one way, - the other)."""
        L = np.asarray(f["loop"], float)
        P = L @ E3.T
        c = P.mean(0)
        return sum(np.cross(P[i] - c, P[(i + 1) % len(P)] - c) @ normal(f["surface"], L[i]) for i in range(len(L)))

    def flat(f, n):
        """The loop laid flat across the normal n (in E3 coordinates)."""
        e = np.linalg.svd(np.vstack([n]))[2][1:]
        return (np.asarray(f["loop"], float) @ E3.T) @ e.T, e

    by = defaultdict(list)
    for fi, f in enumerate(F):
        if not f.get("outer"):
            by[f["surface"]].append(fi)
    dropped = holes = 0
    for k, fs in by.items():
        t = {fi: turn(F[fi]) for fi in fs}
        major = np.sign(sum(np.sign(v) for v in t.values()))
        pts = {fj: np.asarray(F[fj]["loop"], float).mean(0) for fj in fs}

        def encloses(fi):
            """Whether the loop holds another face of its surface inside it (its loop's centre)."""
            L_ = np.asarray(F[fi]["loop"], float)
            n_ = normal(k, L_[0])
            P_, e_ = flat(F[fi], n_)
            return any(_inside(P_, (pts[fj] @ E3.T) @ e_.T) for fj in fs if fj != fi)
        for fi in [fi for fi, v in t.items() if np.sign(v) == -major and encloses(fi)]:
            L = np.asarray(F[fi]["loop"], float)
            if k > 5 and any(m <= 5 for i, _ in F[fi]["cycle"] for m in X["segments"][i]["on"]):
                F[fi]["outer"] = True           # (it runs along the domain's planes: the patch's outer edge)
                dropped += 1
                continue
            x = L.mean(0)                       # (a point of the loop's inside, off its own edge, for the test below)
            n = normal(k, L[0])
            best = None
            for gj in fs:
                if gj == fi or np.sign(t[gj]) != major:
                    continue
                P, e = flat(F[gj], n)
                q = (x @ E3.T) @ e.T
                if _inside(P, q):
                    area = abs(0.5 * sum(P[i, 0] * P[(i + 1) % len(P), 1] - P[(i + 1) % len(P), 0] * P[i, 1]
                                         for i in range(len(P))))
                    if best is None or area < best[0]:
                        best = (area, gj)
            if best is None:
                F[fi]["outer"] = True
                dropped += 1
            else:
                gj = best[1]
                F[gj]["cycle"] = list(F[gj]["cycle"]) + [(i, fw) for i, fw in F[fi]["cycle"]]
                F[gj]["holes"] = F[gj].get("holes", []) + [F[fi]["loop"]]
                F[fi]["outer"] = True
                holes += 1
    pickle.dump(X, open(path, "wb"))
    print(f"{group}: {dropped} outer loops dropped, {holes} made holes of the face round them")


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
