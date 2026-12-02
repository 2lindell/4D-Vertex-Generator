"""Faces of the exact map: a4_arcs' arcs walked on every surface (a4_faces.faces_on), each face given points just
inside it (a4_closed.probes_of) for a4_walls to read whole pieces at. Nothing is classified here.

    python a4_exactmap.py kidecaic        (a4_exactmap_<group>.pkl; then python a4_walls.py kidecaic exact)
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
import a4_closed as Cl  # noqa: E402
import a4_exact as E  # noqa: E402
import a4_faces as A  # noqa: E402
import a4_pieces as P  # noqa: E402

X = SURFS = None


TAGS = None        # (oxitic: the chambers each surface bounds walls in, exactspec)


def _chambers(Q):
    """The chambers an arc lies in or borders (b = (beta2, beta1 + beta2, beta3, beta3 + beta4))."""
    x = Q[len(Q) // 2]
    b1, b4 = x[1] - x[0], x[3] - x[2]
    o1 = [True, False] if abs(b1) < 1e-9 else [b1 > 0]
    o4 = [True, False] if abs(b4) < 1e-9 else [b4 > 0]
    return {{(True, True): "C", (False, True): "R1", (True, False): "R4", (False, False): "Q"}[(a, c)]
            for a in o1 for c in o4}


def walk(k):
    S = SURFS[k]
    segs, Pts = X["segments"], X["points"]
    if TAGS is not None:
        # (oxitic: on surface k, only the arcs of a surface that applies with k in the arc's chamber. The surfaces of
        #  one chamber are met only with each other, so an arc of another chamber's surface crosses this chamber's
        #  arcs with no point where they cross, and faces walked across it are cut through)
        keep = []
        for sg in segs:
            if k not in sg["on"]:
                keep.append(sg)
                continue
            chs = _chambers(np.asarray(sg["pts"], float))
            ok = any(ch in TAGS[k] and any(m != k and ch in TAGS[m] for m in sg["on"]) for ch in chs)
            keep.append(sg if ok else {**sg, "on": set(sg["on"]) - {k}})
        segs = keep
    out = []
    for loops, hc in A.faces_on(k, S, segs, Pts):
        cp = Cl.probes_of(S, k, loops[0], hc[0], segs, frac=0.02)
        pr = Cl.probes_of(S, k, loops[0], hc[0], segs, minlen=2e-3) or cp
        # (points well inside the face, to read it at: the inner vertices of a mesh of it, on the surface)
        inner = []
        try:
            r = A.tri_face(S, [np.asarray(loops[0], float)], k < 4 or S.expr.as_poly().total_degree() == 1)
            if r is not None:
                V = np.asarray(r[0], float)
                nb = len(loops[0])
                inner = list(V[nb:][:: max(1, (len(V) - nb) // 60)])
        except Exception:  # noqa: BLE001
            inner = []
        out.append({"surface": k, "loop": loops[0], "cycle": hc[0], "probes": pr or [], "cut probes": cp or pr or [],
                    "inner pts": inner})
    return k, out


def main(group):
    global X, SURFS
    X = pickle.load(open(DP(f"a4_arcs_{group}.pkl"), "rb"))
    import exactspec
    SP = exactspec.get(group)
    SURFS = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    A.SURFS = SURFS
    global TAGS
    TAGS = [set(t) for t in SP.tags] if getattr(SP, "tags", None) is not None else None
    A.EXACT = True
    E.SING = 1e-8
    t0 = time.time()
    faces = []
    with Pool(4) as pool:
        for k, out in pool.imap_unordered(walk, range(len(SURFS))):
            faces += out
            print(f"  surface {k}: {len(out)} faces ({time.time() - t0:.0f}s)", flush=True)
    faces.sort(key=lambda F: F["surface"])
    X["faces"] = faces
    pickle.dump(X, open(DP(f"a4_exactmap_{group}.pkl"), "wb"))
    print(f"{len(faces)} faces on {len(SURFS)} surfaces")


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
