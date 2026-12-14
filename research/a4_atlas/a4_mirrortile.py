"""A sheet's faces on the domain's own planes checked to tile them: on each plane b_k = 0 (the chamber's triangle), the
faces walked from the arcs (a4_faces.faces_on) must cover the triangle once. Their signed areas, in two of the other
coordinates, must all have one sign (which depends on the plane's projection) and add up to the triangle's area, 1/2.
A sum over 1/2 is a region covered twice (a chamber edge traced twice and split at different points gave that on
ixoic, before a4_faces._drop_spanning); a face of the other sign is a loop walked the wrong way; a shortfall is a
missing face. Ixoic: every mirror of every sheet to 1e-9, but for
one 4e-7 sliver.

    python a4_mirrortile.py ixoic4          (all four planes)
    python a4_mirrortile.py ixoic4 2        (one plane)
"""
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a4_exact as E  # noqa: E402
import a4_faces as F  # noqa: E402
import exactspec  # noqa: E402
from datapath import DP  # noqa: E402


def tile(group: str, k: int, X: dict, surfs: list) -> tuple[int, int, float]:
    res = F.faces_on(k, surfs[k], X["segments"], X["points"])
    a, b = [m for m in range(4) if m != k][:2]

    def area(loop):
        x, y = loop[:, a], loop[:, b]
        return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    areas = [area(np.asarray(loops[0], float)) for loops, _ in res]
    total = float(sum(areas))
    return len(res), sum(x * total < 0 for x in areas), abs(total)


if __name__ == "__main__":
    g = sys.argv[1]
    planes = [int(sys.argv[2])] if len(sys.argv) > 2 else [0, 1, 2, 3]
    X = pickle.load(open(DP(f"a4_arcs_{g}.pkl"), "rb"))
    SP = exactspec.get(g)
    surfs = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    F.SURFS, F.EXACT, E.SING = surfs, True, 1e-8
    bad = 0
    for k in planes:
        t = time.time()
        n, neg, total = tile(g, k, X, surfs)
        ok = neg == 0 and abs(total - 0.5) < 1e-9
        bad += not ok
        print(f"{g} b{k + 1} = 0: {n} faces, {neg} of the other sign, area {total:.12f} of 0.5 "
              f"{'ok' if ok else 'MISMATCH'} ({time.time() - t:.0f} s)")
    sys.exit(1 if bad else 0)
