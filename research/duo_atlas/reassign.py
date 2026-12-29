"""A duoprism P,Q family (P, Q even) holds the duoantiprism P/2,Q/2 family too: the P/2,Q/2-duoantiprism's group
turns each circle by 1/P. Such a group (one that fits in the duoantiprism's full group, after a translation and a
symmetry of the square) belongs to that family, not the duoprism's. This marks them in families.json:
"belongs": "duoantiprism P/2,Q/2" (out of the page's range when P/2 or Q/2 is 2).

    python3 reassign.py
"""
from __future__ import annotations

import json
import os
from fractions import Fraction as Fr
from math import lcm

import families as F
from four_d_vertex_generator import toroidal as T

HERE = os.path.dirname(os.path.abspath(__file__))


def fits(gens, G, L):
    shifts = [(Fr(i, L), Fr(j, L)) for i in range(L) for j in range(L)]
    return any(all(F.conj_gen(g, s, B) in G for g in gens) for B in F.SQUARE for s in shifts)


def main():
    fams = json.load(open(os.path.join(HERE, "families.json")))
    for f in fams:
        p, q = f["p"], f["q"]
        if f["kind"] != "duoprism" or p % 2 or q % 2:
            continue
        gk, gp = F.full_group("duoantiprism", p // 2, q // 2)
        G2 = F.closure(T.CLASSES[gk].build(*gp))
        L = lcm(4 * p, 4 * q)
        n = 0
        for g in f["groups"]:
            gens = [(tuple(map(tuple, A)), (Fr(t[0]), Fr(t[1]))) for A, t in g["gens"]]
            if fits(gens, G2, L):
                g["belongs"] = f"duoantiprism {p // 2},{q // 2}"
                n += 1
        print(p, q, len(f["groups"]), "groups,", n, "in the duoantiprism", p // 2, q // 2, "family", flush=True)
    json.dump(fams, open(os.path.join(HERE, "families.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
