"""The second shapes of the two ixitic arrangements that are two shapes each (ixitic_pieces.py): Asbethi (atlas
sisbethi_or_unnamed_1, key 270d63cd9ba9) is two families of region, A in volumes 0 and 10, B in 14 and 18, nothing in
Ixoic joining them; Apysbethi (ixitic_wall_03, cb91436c3354) is the wall between Besbethi and each, so two walls too.
The atlas's seeds lie in family A (volume 0; the wall between volumes 0 and 2), so the atlas's entries stay family
A and family B gets an entry of its own here, with a seed of its own:
- the region: the deepest of many sample points of volume 14 (farthest from every surface), read again;
- the wall: where the straight segment from a point of Besbethi's volume 2 to a near point of volume 14 crosses the
  surface between them, bisected to 1e-15, read again as Apysbethi and checked to have volumes 2 and 14 beside it.

The new keys are the old with "b": symmap's ixitic definition adds these entries to the atlas's shapes, the viewer
(symmap/sheets.py) gives family B's volumes and the wall faces beside them the new keys, and the Hyic Isogonals page
lists them.

    cd research && python h4_atlas/ixitic_families.py      -> hyic_atlas/ixitic_families.json
"""
import os, sys, json, pickle
import numpy as np, sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.dirname(HERE)
sys.path[:0] = [RES, os.path.join(RES, "hyic_atlas"), os.path.join(RES, "a4_atlas")]
from symmap.definition import load
from symmap.sphere import _spec, Reader
from symmap.polytope import domain_samples
import exactspec

S = load("ixitic"); X = pickle.load(open(os.path.join(HERE, "exact", "ixitic_exact.pkl"), "rb"))
pv = {(i, p): v for v, vol in enumerate(X["volumes"]) for i, p in vol["pieces"]}
specs = {i: _spec(S, i) for i in range(10)}
fns = {i: [sp.lambdify([exactspec.B], e, "numpy") for e in specs[i].exprs] for i in range(10)}
grads = {i: [[sp.lambdify([exactspec.B], sp.diff(e, v), "numpy") for v in exactspec.B] for e in specs[i].exprs]
         for i in range(10)}
readers = {}

REGION, WALL = "270d63cd9ba9", "cb91436c3354"
FAM_B = [14, 18]                                        # (ixitic_pieces.json: family B's volumes)
BESIDE = 2                                              # (Besbethi's volume beside volume 14)


def read(i, b):
    if i not in readers:
        readers[i] = Reader(S, i, specs[i])
    return readers[i].read([np.asarray(b, float)])[0]


def vol(i, b):
    return pv.get((i, X["sheets"][i]["pid"].get(tuple(int(np.sign(float(f(b)))) for f in fns[i][4:]))))


def depth(i, b):
    d = min(b)
    for f, g in zip(fns[i][4:], grads[i][4:]):
        gv = np.array([float(t(b)) for t in g])
        d = min(d, abs(float(f(b))) / max(np.linalg.norm(gv - gv.mean()), 1e-12))
    return d


samples = domain_samples(20000, 13)
best = None
for i in range(10):
    for b in samples:
        if vol(i, b) == FAM_B[0]:
            d = depth(i, b)
            if best is None or d > best[0]:
                best = (d, i, b)
d0, ri, rb = best
assert read(ri, rb) == REGION, "the region seed does not read Asbethi's arrangement"
print(f"region seed: sheet {ri}, depth {d0:.4f}, beta {np.round(rb, 6)}")

# the wall: points of volume 2 and of volume 14 on one sheet, nearest pairs first; bisect where the segment crosses
pairs = []
for i in range(10):
    A_ = [b for b in samples if vol(i, b) == BESIDE]
    B_ = [b for b in samples if vol(i, b) == FAM_B[0]]
    if A_ and B_:
        A_, B_ = np.array(A_), np.array(B_)
        D = np.linalg.norm(A_[:, None] - B_[None], axis=2)
        for a, c in zip(*np.unravel_index(np.argsort(D, axis=None)[:200], D.shape)):
            pairs.append((D[a, c], i, A_[a], B_[c]))
pairs.sort(key=lambda t: t[0])
wall = None
for _d, i, a, c in pairs:
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        y = a + m * (c - a)
        if vol(i, y) == BESIDE:
            lo = m
        else:
            hi = m
    y = a + (lo + hi) / 2 * (c - a)
    if vol(i, a + hi * (c - a)) != FAM_B[0]:                    # (another volume between them: not this wall)
        continue
    if read(i, y) == WALL:
        wall = (i, y)
        break
assert wall is not None, "no point of the wall between volumes 2 and 14 found"
wi, wb = wall
print(f"wall seed: sheet {wi}, beta {np.round(wb, 6)}")

entries = [
    {"name": "ixitic_region_24b", "key": REGION + "b", "of": REGION, "kind": "region", "degrees": 3,
     "seed": [float(t) for t in rb], "sheet": f"ix{ri}", "volumes": FAM_B,
     "why": "Asbethi's arrangement, family B: volumes 14 and 18 of the exact map, which no element of Ixoic carries "
            "onto family A's (0 and 10); bounded by stotathi, gastethi, misrethi and bepysbethi"},
    {"name": "ixitic_wall_03b", "key": WALL + "b", "of": WALL, "kind": "wall", "degrees": 2,
     "seed": [float(t) for t in wb], "sheet": f"ix{wi}", "beside": REGION + "b",
     "why": "Apysbethi's arrangement, family B: the wall between Gasbethi and Besbethi (Asbethi's family B), which "
            "no element of Ixoic carries onto Apysbethi, the wall between Gasbethi and Asbethi"},
]
json.dump({"_about": __doc__.strip().split("\n\n")[0], "shapes": entries},
          open(os.path.join(RES, "hyic_atlas", "ixitic_families.json"), "w"), indent=1)
print("written hyic_atlas/ixitic_families.json")
