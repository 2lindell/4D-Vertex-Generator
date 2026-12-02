"""Oxitic's map on the whole 3-sphere (the swirlprism sphere map's way: sphere_map/build.py, steps 3-5, on
claude/sharp-rubin-c0puiw). The map's domain D = C u r4 C tiles S^3 under oxitic's 576 elements, once. Each face of D's
boundary is glued to the copy beyond it: the point just outside the face, carried by the one element that brings it back
into D, lies in a piece of D (found by its signs, f4_signmap). So

  * a region's volumes in D (pieces joined across faces that are no wall) join across D's boundary faces that are no
    wall, copy to copy: its components on S^3, their orbits under oxitic and each one's stabiliser;
  * a wall face on D's boundary (a mirror's wall) gets the region beyond it, its second side;
  * closure: a boundary face that is no wall must have the same region on both sides.

    python f4_sphere.py oxitic       (after f4_signmap.py)

Writes exact/f4_sphere_<group>.json (the components, the walls' region pairs with both sides, the checks) and .pkl.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "a4_atlas"))   # (the exact-map steps' code)
from datapath import DP  # noqa: E402  (F4 data in f4_atlas/exact)
from f4_signmap import chamber  # noqa: E402

EPS = 1e-7


def group_elements(sub):
    """The group's elements as 4x4 matrices on beta (C's coordinates)."""
    import exactspec
    code = ("import json, numpy as np\nimport group as G\n"
            "print(json.dumps([(G.UNIT @ g @ G.X).tolist() for g in G.ELEMENTS]))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=exactspec.CON,
                       env={**os.environ, "CONTIC_SUB": sub}, check=True)
    return np.array(json.loads(r.stdout))


def main(group):
    import exactspec
    SP = exactspec.get(group)
    B = exactspec.B
    Mb = SP.M                                   # (beta = Mb T)
    Bm = np.linalg.inv(Mb)
    U, Ui, W = exactspec.f4_frame()
    W4 = np.array(W[3].evalf(), float)
    X = pickle.load(open(DP(f"a4_exactmap_{group}.pkl"), "rb"))
    faces = X["faces"]
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    name_of, wall = SM["names"], SM["wall"]           # (the atlas's walls, and any it misses, f4_signmap)
    nm = lambda k: name_of.get(k, k)  # noqa: E731
    side_piece, region, vol = SM["side_piece"], SM["region"], SM["volume"]
    key_of = {k: i for i, k in enumerate(SM["pieces"])}
    nS = len(SP.exprs)
    fns = [sp.lambdify([B], e, "numpy") for e in SP.exprs]
    active = {ch: [k for k in range(nS) if ch in SP.tags[k]] for ch in ("C", "R4")}
    G0 = group_elements(SP.sub)
    W1 = np.array(W[0].evalf(), float)
    Sw = np.eye(4)[[3, 2, 1, 0]]
    # (K = oxitic with r1 r4, which normalises it (its images are congruent): K's copies of D = C u r4 C cover S^3
    #  twice, each chamber's own swap (C's, and r4 C's: r4 swap r4) carrying D's two halves onto each other; a volume
    #  and its swap image are then one volume of S^3. Oxitic's copies alone cover C twice and never reach r1 r4 C)
    Gl = [g for g in G0]
    seen_ = {tuple(np.round(g, 6).ravel()) for g in Gl}
    i_ = 0
    while i_ < len(Gl):
        for s_ in (W1 @ W4,):
            h = s_ @ Gl[i_]
            k_ = tuple(np.round(h, 6).ravel())
            if k_ not in seen_:
                seen_.add(k_)
                Gl.append(h)
        i_ += 1
    G = np.array(Gl)
    nG = len(G)
    gid = {tuple(np.round(g, 6).ravel()): i for i, g in enumerate(G)}
    e0 = gid[tuple(np.round(np.eye(4), 6).ravel())]
    report = defaultdict(list)
    report["group order"] = nG

    def in_D(b):
        return "C" if b.min() > 1e-12 else "R4" if (W4 @ b).min() > 1e-12 else None

    def piece_at(T):
        """The piece of D holding the point T (T coordinates; well inside its chamber's surfaces)."""
        ch = chamber(T)
        if ch not in active:
            return None, ch
        v = np.array([float(f(T)) for f in fns])
        key = (ch, tuple(int(np.sign(v[m])) for m in active[ch]))
        return key_of.get(key), ch

    # (the boundary faces: a mirror's (or beta1 = 0's) face, side 1 beyond D)
    lin = {k: np.array([float(sp.diff(SP.exprs[k], B[j])) for j in range(4)]) for k in range(5)}   # (the planes)
    glue = []                     # (face, piece inside, element g, piece beyond: g (point beyond) in D)
    for (fi, sd), p in side_piece.items():
        if sd != 1 or p is not None:
            continue
        x = SM["points"][fi]
        k = faces[fi]["surface"]
        grad = lin[k]
        y = x - EPS * grad / np.linalg.norm(grad)            # (just beyond D)
        by = Mb @ y
        hits = []
        for i, g in enumerate(G):
            if i == e0:
                continue
            bz = g @ by
            if in_D(bz):
                hits.append((i, bz))
        if len(hits) != 2:
            report["boundary faces brought back into D by other than two elements"].append((int(fi), len(hits)))
            if not hits:
                continue
        i, bz = hits[0]
        q, ch = piece_at(Bm @ bz)
        if q is None:
            report["boundary faces whose image lies in no known piece"].append((int(fi), ch))
            continue
        glue.append((fi, side_piece[(fi, 0)], i, q))
    report["boundary faces glued"] = len(glue)

    # (closure: across a boundary face that is no wall, the same region)
    for fi, p, i, q in glue:
        if fi not in wall and region[p] != region[q]:
            report["boundary faces that are no wall with two regions (closure fails)"].append(
                (int(fi), nm(region[p]), nm(region[q])))
    # (a mirror's wall face: its second side, the region beyond)
    mirror_pairs = defaultdict(Counter)
    across = {}
    for fi, p, i, q in glue:
        if fi in wall:
            across[fi] = region[q]
            mirror_pairs[nm(wall[fi])][" | ".join(sorted(map(str, (nm(region[p]), nm(region[q])))))] += 1
    report["mirror walls' region pairs (faces)"] = {w: dict(c) for w, c in sorted(mirror_pairs.items())}

    # (region components on S^3: nodes (copy c, volume v); across a boundary face that is no wall, the volume beyond in
    #  copy c is v' in copy c g^-1, where g carries the point beyond back into D)
    vols = sorted(set(vol))
    vix = {v: j for j, v in enumerate(vols)}
    nV = len(vols)
    mult = np.zeros((nG, nG), int)
    for a in range(nG):
        for b in range(nG):
            mult[a, b] = gid[tuple(np.round(G[a] @ G[b], 6).ravel())]
    inv = np.array([int(np.where(mult[a] == e0)[0][0]) for a in range(nG)])
    par = np.arange(nG * nV)

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    # (copies: copy c is G[c] D. The point beyond D at face f lies in G[g]^-1 D, at G[g]^-1 (piece q); so copy c's volume
    #  of p meets copy c * g^-1's volume of q)
    for fi, p, i, q in glue:
        if fi in wall:
            continue
        a_, b_ = vix[vol[p]], vix[vol[q]]
        for c in range(nG):
            ra, rb = root(c * nV + a_), root(mult[c, inv[i]] * nV + b_)
            if ra != rb:
                par[ra] = rb
    # (each volume's swap image: a point of each piece (just off one of its faces) carried by its chamber's swap)
    s_of = {"C": gid[tuple(np.round(Sw, 6).ravel())], "R4": gid[tuple(np.round(W4 @ Sw @ W4, 6).ravel())]}
    rep = {}
    for (fi, sd), p in side_piece.items():
        if p is None or p in rep:
            continue
        x = SM["points"][fi]
        k = faces[fi]["surface"]
        h = 1e-6
        gr = np.array([(fns[k](x + h * e) - fns[k](x - h * e)) / (2 * h) for e in np.eye(4)])
        gr = gr - gr.mean()
        y = x + (1 if sd == 0 else -1) * EPS * gr / np.linalg.norm(gr)
        if piece_at(y)[0] == p:
            rep[p] = y
    report["pieces with a point found in them"] = f"{len(rep)} of {len(vol)}"
    vol_s, bad_s = {}, Counter()
    for p, y in rep.items():
        ch = SM["pieces"][p][0]
        g_ = s_of[ch]
        q, _ = piece_at(Bm @ (G[g_] @ (Mb @ y)))
        if q is None:
            bad_s["swap image in no known piece"] += 1
            continue
        if region[q] != region[p]:
            bad_s[f"swap image of {nm(region[p])} in {nm(region[q])}"] += 1
        if vol[p] in vol_s and vol_s[vol[p]][1] != vol[q]:
            bad_s["a volume's pieces carried into two volumes"] += 1
        vol_s[vol[p]] = (g_, vol[q])
    report["swap images (closure: each in a piece of the same region)"] = dict(bad_s) or "all agree"
    report["volumes carried onto themselves by their swap"] = sum(1 for v, (g_, w) in vol_s.items() if v == w)
    for v, (g_, w) in vol_s.items():
        a_, b_ = vix[v], vix[w]
        for c in range(nG):
            # (copy c's volume v is copy c s^-1's volume s v)
            ra, rb = root(c * nV + a_), root(mult[c, inv[g_]] * nV + b_)
            if ra != rb:
                par[ra] = rb
    comp = np.array([root(n) for n in range(nG * nV)])
    vol_region = {v: region[min(p for p in range(len(vol)) if vol[p] == v)] for v in vols}
    out = {}
    for r in sorted(set(vol_region.values()), key=lambda r: str(nm(r))):
        mine = [vix[v] for v in vols if vol_region[v] == r]
        orbits, seen = [], set()
        for a_ in mine:
            K = comp[e0 * nV + a_]
            if K in seen:
                continue
            # (the orbit of K: the components holding some copy of a volume of K's own volumes)
            stab = [c for c in range(nG) if comp[c * nV + a_] == K]
            orbit_vols = sorted({vols[b_] for b_ in mine for c in range(nG) if comp[c * nV + b_] == K})
            for b_ in mine:
                for c in range(nG):
                    if comp[c * nV + b_] == K:
                        seen.add(comp[e0 * nV + b_])
            seen.add(K)
            orbits.append({"stabiliser": len(stab), "components": nG // len(stab),
                           "volumes of D per component": sum(1 for b_ in mine for c in range(nG)
                                                              if comp[c * nV + b_] == K)})
        out[str(nm(r))] = orbits
    report["regions on S^3 (orbits of components)"] = out
    pickle.dump({"glue": glue, "across": across, "comp": comp, "vols": vols, "elements": G, "vol_swap": vol_s,
                 "swap_of": s_of, "mult": mult, "inv": inv, "piece_point": rep},
                open(DP(f"a4_sphere_{group}.pkl"), "wb"))
    json.dump(report, open(DP(f"a4_sphere_{group}.json"), "w"), indent=1, default=str)
    print(json.dumps(report, indent=1, default=str)[:7000])


if __name__ == "__main__":
    for g_ in sys.argv[1:]:
        main(g_)
