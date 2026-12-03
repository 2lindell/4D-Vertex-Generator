"""Every sign piece of the oxitic map (f4_signmap: a cell of the arrangement in one of T's chambers) read exactly, at
a point just off one of its faces on its side: a piece lies in one region, so this names each piece's region without
the volumes (pieces joined across faces taken as no wall), which joined some regions across walls. Saved in batches
to exact/f4_pieceread_<group>.pkl (piece index -> key), so a stopped run goes on. (python f4_pieceread.py oxitic)"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "a4_atlas"))
from datapath import DP  # noqa: E402


def piece_points(group):
    """A point inside each piece: a face's point, stepped to the piece's side along the face's surface normal."""
    import sympy as sp
    import exactspec
    SP = exactspec.get(group)
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    EX = pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb"))
    key = {k: i for i, k in enumerate(SM["pieces"])}
    fns = [sp.lambdify([exactspec.B], e, "numpy") for e in SP.exprs]
    grads = {}
    act = {c: [k for k in range(len(fns)) if c in SP.tags[k]] for c in ("C", "R1", "R4", "Q")}
    names = ("C", "R1", "R4", "Q")

    def piece_of(y):
        c = names[(0 if y[3] > y[2] else 2) if y[1] > y[0] else (1 if y[3] > y[2] else 3)]
        return key.get((c, tuple(int(np.sign(float(fns[k](y)))) for k in act[c])))
    out = {}
    for (fi, sd), p in SM["side_piece"].items():
        if p is None or p in out or fi not in SM["points"]:
            continue
        x = np.asarray(SM["points"][fi], float)
        s = EX["faces"][fi]["surface"]
        if s not in grads:
            grads[s] = sp.lambdify([exactspec.B], [sp.diff(SP.exprs[s], b) for b in exactspec.B], "numpy")
        n = np.broadcast_to(np.asarray(grads[s](x), float), (4,)).copy()
        n -= n.mean()
        n /= np.linalg.norm(n)
        for eps in (1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5):
            y = x + eps * n
            if y.min() >= 0 and piece_of(y) == p:
                out[p] = y / y.sum()
                break
    return out, len(SM["pieces"])


def main(group="oxitic", batch=600):
    import exactspec
    SP = exactspec.get(group)
    path = os.path.join(HERE, "exact", f"f4_pieceread_{group}.pkl")
    got = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    pts, n = piece_points(group)
    todo = [p for p in sorted(pts) if p not in got]
    print(f"{group}: {n} pieces, a point inside {len(pts)}; {len(got)} read before, {len(todo)} to read", flush=True)
    for s in range(0, len(todo), batch):
        t = time.time()
        ids = todo[s:s + batch]
        got.update(zip(ids, SP.classify([pts[p] for p in ids], tol=1e-9)))
        pickle.dump(got, open(path + ".tmp", "wb"))
        os.replace(path + ".tmp", path)
        print(f"  {min(s + batch, len(todo))}/{len(todo)} ({time.time() - t:.0f}s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["oxitic"]))
