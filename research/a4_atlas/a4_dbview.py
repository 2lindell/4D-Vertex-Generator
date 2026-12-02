"""The seed solve's shapes narrowed to the closed database's domain (f4_atlas/f4_atlasdb.py), where there is one: the
wall pieces are its faces (a wall between two region volumes), the regions' sides and shells only the faces beside its
chosen volumes, the lines and points only those on such faces. So the map drawn is the database's: each region volume
once, whole.

    SS = narrow(group, SS, X)      # (a4_exactpieces, f4_curved)
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from datapath import DP


def narrow(group, SS, X):
    path = DP(f"a4_atlasdb_{group}.pkl")
    if SS is None or not os.path.exists(path):
        return SS
    DB = pickle.load(open(path, "rb"))
    SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
    faces = X["faces"]
    chosen = set(DB["chosen"])
    vol, side_piece = SM["volume"], SM["side_piece"]
    key_of_name = {v: k for k, v in SM["names"].items()}

    def beside(fi):
        return any(side_piece.get((fi, sd)) is not None and vol[side_piece[(fi, sd)]] in chosen for sd in (0, 1))
    mine = {fi for fi, _ in side_piece if beside(fi)}
    pieces = []
    for r in DB["faces"]:
        fs = r["faces"]
        cnt = {}
        for fi in fs:
            for i, _ in faces[fi]["cycle"]:
                cnt[i] = cnt.get(i, 0) + 1
        edges = [(i, fw) for fi in fs for i, fw in faces[fi]["cycle"] if cnt[i] % 2]
        deep = SM["points"].get(max(fs, key=lambda f: len(faces[f]["cycle"])))
        pieces.append({"surface": r["surface"], "faces": sorted(fs), "edges": edges, "deep": np.asarray(deep, float),
                       "depth": 0.0, "key": key_of_name.get(r["wall"], r["wall"]), "inserted": False, "wall": True})
    wall = {fi: k for fi, k in SM["wall"].items() if fi in mine}
    arcs = {i for fi in mine for i, _ in faces[fi]["cycle"]}
    pts = {v for i in arcs for v in X["segments"][i]["ends"]}
    out = dict(SS)
    out.update(pieces=pieces, wall=wall,
               side_key={fi: k for fi, k in SM["side_key"].items() if fi in mine},
               seg_key={i: k for i, k in SS["seg_key"].items() if i in arcs},
               pt_key={v: k for v, k in SS["pt_key"].items() if v in pts},
               names=SM["names"])
    return out


class Domain:
    """The database's domain, for placing points: which chosen volume a point lies in, and a point's images (under oxitic
    with r1 r4, f4_sphere's elements) that lie in a chosen volume or on its faces."""

    # (the map's domain in T coordinates: the half of T where b2 >= b1, bounded by beta2 = 0 (b1 = 0), beta1 = 0
    #  (b2 = b1), beta3 = 0 (b3 = 0) and beta3 + beta4 = 0 (b4 = 0); its corners, each opposite one of those planes)
    CORNERS = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.5, 0.5, 0, 0]], float)
    FACES = [(0, "β2 = 0", (1, 2, 3)), (4, "β1 = 0", (0, 1, 2)), (2, "β3 = 0", (0, 2, 3)), (3, "β3 + β4 = 0", (0, 1, 3))]

    def __init__(self, group):
        import sympy as sp
        import exactspec
        self.SP = SP = exactspec.get(group)
        self.Mb = np.asarray(SP.M, float)
        self.Bm = np.linalg.inv(self.Mb)
        self.DB = pickle.load(open(DP(f"a4_atlasdb_{group}.pkl"), "rb"))
        SM = pickle.load(open(DP(f"a4_signmap_{group}.pkl"), "rb"))
        SPH = pickle.load(open(DP(f"a4_sphere_{group}.pkl"), "rb"))
        self.G = np.asarray(SPH["elements"], float)
        self.vol, self.region = SM["volume"], SM["region"]
        self.key = {k: i for i, k in enumerate(SM["pieces"])}
        self.chosen = set(self.DB["chosen"])
        self.fns = [sp.lambdify([exactspec.B], e, "numpy") for e in SP.exprs]
        self.act = {c: [k for k in range(len(self.fns)) if c in SP.tags[k]] for c in ("C", "R4")}

    @staticmethod
    def chamber(x):
        b1, b4 = x[1] - x[0], x[3] - x[2]
        return {(True, True): "C", (False, True): "R1", (True, False): "R4", (False, False): "Q"}[(b1 > 0, b4 > 0)]

    def volume_at(self, x):
        x = np.asarray(x, float)
        if not np.all(np.isfinite(x)):
            return None
        c = self.chamber(x)
        if c not in self.act or x.min() < -1e-12:
            return None
        p = self.key.get((c, tuple(int(np.sign(self.fns[k](x))) for k in self.act[c])))
        return None if p is None else self.vol[p]

    def images(self, x, region_point=True, eps=1e-6, tries=8):
        """x's images (T coordinates) in the domain: in a chosen volume (a region's point), or, for a point on walls,
        with a chosen volume beside it (a step off it in some direction lands in one)."""
        b = self.Mb @ np.asarray(x, float)
        out = []
        rng = np.random.default_rng(0)
        for g in self.G:
            y = self.Bm @ (g @ b)
            if not np.all(np.isfinite(y)) or y.sum() <= 1e-12:
                continue
            y = y / y.sum()
            if y.min() < -1e-9 or y[1] < y[0] - 1e-9 or self.chamber(y + np.array([0, 1e-12, 0, 0])) not in ("C", "R4"):
                continue
            if region_point:
                if self.volume_at(y) in self.chosen:
                    out.append(y)
            else:
                for _ in range(tries):
                    d = rng.normal(size=4)
                    d -= d.mean()
                    if self.volume_at(y + eps * d / np.linalg.norm(d)) in self.chosen:
                        out.append(y)
                        break
        uniq = []
        for y in out:
            if all(np.linalg.norm(y - u) > 1e-9 for u in uniq):
                uniq.append(y)
        return uniq
