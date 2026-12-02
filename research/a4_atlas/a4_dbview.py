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
