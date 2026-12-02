"""Arcs completed by the swap: where a curve's traced arcs and its swap curve's do not carry onto each other, the side
traced worse (larger residual on its surfaces) is replaced by the exact swap image of the other (a4_arcs_<group>.pkl,
the old file kept as a4_arcs_<group>.pre_swapfix.pkl). The swap is an exact symmetry of the arrangement, so the
image of an arc is an arc of the swapped curve, to the residual of the arc it came from.

A trace can run past a known point where many curves meet (on the swap's axis, say) and come back as a loop, or follow a
neighbouring branch 1e-4 off; its swap curve, traced from other level points, usually has the right arcs.

    python a4_swapfix.py kicontic        (then a4_exactmap, a4_walls ... exact, a4_exactpieces)
"""
from __future__ import annotations

import os
import pickle
import shutil
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
import a4_exact as E  # noqa: E402
import a4_walls as W  # noqa: E402


def unmatched(segs, Pts, swap, perm):
    """Segments with no swap image among segs, and the point map of the swap."""
    live = sorted({e for t in segs for e in t["ends"]})
    tree = cKDTree(np.array([Pts[v] for v in live]))
    pt_sw = {}
    for v in live:
        d, j = tree.query(swap(np.asarray(Pts[v], float)))
        if d < 1e-6:
            pt_sw[v] = live[j]
    by_ends = defaultdict(list)
    for j, t in enumerate(segs):
        by_ends[frozenset(t["ends"])].append(j)
    bad = []
    for i, t in enumerate(segs):
        a, b = t["ends"]
        if a not in pt_sw or b not in pt_sw:
            bad.append(i)
            continue
        Q = np.asarray(t["pts"], float)[:, perm]
        d = [max(W.seg_dist(Q[m], segs[j]["pts"]) for m in (len(Q) // 4, len(Q) // 2, 3 * len(Q) // 4))
             for j in by_ends.get(frozenset((pt_sw[a], pt_sw[b])), ())]
        if not d or min(d) >= 1e-6:
            bad.append(i)
    return bad, pt_sw


def main(group):
    import exactspec
    SP = exactspec.get(group)
    surfs = [E.Surf(e, n) for n, e in zip(SP.names, SP.exprs)]
    path = DP(f"a4_arcs_{group}.pkl")
    X = pickle.load(open(path, "rb"))
    segs, Pts = X["segments"], X["points"]
    bad, pt_sw = unmatched(segs, Pts, SP.swap, SP.perm)
    # (the surfaces' swap, exactly: the surface whose polynomial is the swapped one's, up to a factor)
    B = exactspec.B
    sw = {}
    for k, e in enumerate(SP.exprs):
        g = e.subs({B[j]: B[SP.perm[j]] for j in range(4)}, simultaneous=True)
        sw[k] = next((m for m, h in enumerate(SP.exprs) if exactspec.same_surface(g, h)), None)

    def surf_sw(k, i=None):
        return sw[k]

    def resid(i):
        Q = np.asarray(segs[i]["pts"], float)
        return max(W.REL(surfs[k], q) for k in segs[i]["on"] for q in Q[1:-1]) if len(Q) > 2 else 0.0
    # (the unmatched segments by their surfaces, each set paired with its swap set)
    by_on = defaultdict(list)
    for i in bad:
        by_on[frozenset(segs[i]["on"])].append(i)
    drop, add, done = set(), [], set()
    for on, mine in by_on.items():
        if on in done:
            continue
        on_sw = frozenset(surf_sw(k, mine[0]) for k in on)
        theirs = by_on.get(on_sw, [])
        done |= {on, on_sw}
        if on_sw == on or not theirs:
            print(f"  surfaces {sorted(on)}: {len(mine)} unmatched segments, no unmatched swap side; left as they are")
            continue
        rm, rt = max(resid(i) for i in mine), max(resid(i) for i in theirs)
        good, worse = (mine, theirs) if rm <= rt else (theirs, mine)
        good_on = on if good is mine else on_sw
        worse_on = on_sw if good is mine else on
        if any(a not in pt_sw for i in good for a in segs[i]["ends"]):
            print(f"  surfaces {sorted(good_on)}: an end with no swap image; left as they are")
            continue
        print(f"  surfaces {sorted(worse_on)}: segments {worse} (residual {max(rm, rt):.1e}) replaced by the swap "
              f"images of {good} on {sorted(good_on)} (residual {min(rm, rt):.1e})")
        drop |= set(worse)
        for i in good:
            t = segs[i]
            add.append({**t, "ends": tuple(pt_sw[a] for a in t["ends"]),
                        "pts": np.asarray(t["pts"], float)[:, SP.perm],
                        "on": {surf_sw(k, i) for k in t["on"]},
                        "curve": segs[worse[0]].get("curve", t.get("curve"))})
    if not drop and not add:
        print("  nothing to replace")
        return
    shutil.copy(path, path.replace(".pkl", ".pre_swapfix.pkl"))
    X["segments"] = [t for i, t in enumerate(segs) if i not in drop] + add
    pickle.dump(X, open(path, "wb"))
    left, _ = unmatched(X["segments"], Pts, SP.swap, SP.perm)
    print(f"{len(drop)} segments replaced by {len(add)}; {len(left)} segments with no swap image left")


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
