"""How the cells of an H4-family polychoron are joined: for each face orbit, the cells on its two sides; for each
edge orbit, the cells around it; the cells at a vertex. Two shapes with every count and edge valence alike but
different arrangement keys differ here (e.g. ixoic Magypsobted and ixoic_line_90: which cells meet at the edges
six cells share).

    HYIC_SUB=ixo2 python hyic_atlas/incidence.py "[b1, b2, b3, b4]" [hull_tol]
"""
import sys, json, numpy as np
from collections import Counter, defaultdict
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import group as G
seed = json.loads(sys.argv[1]); tol = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-7
info = G.classify(seed, tol)
V, idx, faces, cells, perms, cc, fc = info["_hull"]
print("key", info["key"], "verts", len(V), "cells", len(cells))
cell_sets = [frozenset(v for f in c for v in faces[f]) for c in cells]
corb = {}
ctype = {}
for o, cl in enumerate(sorted(cc, key=lambda cl: (len(cl), len(cell_sets[cl[0]]), len(cells[cl[0]])))):
    for c in cl: corb[c] = o
    ctype[o] = f"C{o}:{len(cl)}x[{len(cell_sets[cl[0]])}v{len(cells[cl[0]])}f]"
# faces: cells on both sides
fcells = defaultdict(list)
for c, fl in enumerate(cells):
    for f in fl: fcells[f].append(c)
forb = {}
for o, cl in enumerate(fc):
    for f in cl: forb[f] = o
fsum = Counter()
for o, cl in enumerate(fc):
    f = cl[0]
    fsum[(len(cl), len(faces[f]), tuple(sorted(ctype[corb[c]] for c in fcells[f])))] += 1
print("faces (count, sides, cells on its two sides):")
for k, v in sorted(fsum.items()): print("  ", k, "x", v)
# edges: cells around each edge, by orbit
E = {}
for c, fl in enumerate(cells):
    for f in fl:
        F = faces[f]
        for a, b in zip(F, F[1:] + F[:1]):
            E.setdefault(frozenset((a, b)), set()).add(c)
ec = G._classes(list(E), perms)
el = list(E)
esum = Counter()
for cl in ec:
    e = el[cl[0]]
    esum[(len(cl), tuple(sorted(ctype[corb[c]] for c in E[e])))] += 1
print("edges (count, cells around it):")
for k, v in sorted(esum.items()): print("  ", k, "x", v)
# vertex 0: cells at it
v0 = 0
print("vertex: cells at it:", sorted(Counter(ctype[corb[c]] for c, s in enumerate(cell_sets) if v0 in s).items()))
