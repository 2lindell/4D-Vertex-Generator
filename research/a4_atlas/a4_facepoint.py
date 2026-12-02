"""A face's reading point: of its sample points (inner pts, probes), the one farthest from its loop among those that lie
inside it. Inside: the loop and the point laid flat across the face's mean normal (the plane through the loop's centre
square to it), and the point inside the flat loop (ray casting). A sample point can lie off the face (a probe beside
it); taken, it reads the wrong shape and names the wrong pieces beside the face.

    face_point(F, grad)      # grad(x) -> the face surface's gradient at x (4 numbers)
"""
from __future__ import annotations

import numpy as np


def _inside(P, x):
    c = False
    n = len(P)
    for i in range(n):
        (x1, y1), (x2, y2) = P[i], P[(i + 1) % n]
        if (y1 > x[1]) != (y2 > x[1]) and x[0] < x1 + (x[1] - y1) * (x2 - x1) / (y2 - y1):
            c = not c
    return c


def face_point(F, grad):
    cand = [np.asarray(x, float) for x in list(F.get("inner pts", [])) + list(F["probes"])]
    if not cand:
        return None
    L = np.asarray(F["loop"], float)
    Lh = np.vstack([L] + [np.asarray(h, float) for h in F.get("holes", [])])
    far = lambda c: float(np.min(np.linalg.norm(Lh - c, axis=1)))  # noqa: E731     (from its edges, holes too)
    step = max(1, len(L) // 40)
    n = np.mean([grad(x) for x in L[::step]], 0)
    n = n - n.mean()
    if np.linalg.norm(n) < 1e-14:
        return max(cand, key=far)
    n /= np.linalg.norm(n)
    e = np.linalg.svd(np.vstack([np.ones(4) / 2, n]))[2][2:]
    P = L @ e.T
    H = [np.asarray(h, float) @ e.T for h in F.get("holes", [])]      # (a4_outerloops: a face's holes)
    ins = [c for c in cand if _inside(P, e @ c) and not any(_inside(h, e @ c) for h in H)]
    return max(ins or cand, key=far)
