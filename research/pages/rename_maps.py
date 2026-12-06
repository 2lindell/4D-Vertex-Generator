"""Rename shapes in built map files (the kidecaic A4 map, the kicontic F4 map) by rename_<group>.json: every type's id
and full name, and every reference to an id (walls, lines, edges, markers, shells, outlines, separates). The atlas
field keeps the atlas's own name. (python rename_maps.py [groups])"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"kidecaic": [os.path.join(HERE, "..", "a4_atlas", "a4_map_kidecaic.json"),
                      os.path.join(HERE, "..", "a4_atlas", "a4_map_kidecaic_exact.json"),
                     os.path.join(HERE, "..", "a4_atlas", "a4_map_iodecaic_exact.json")],
         "kicontic": [os.path.join(HERE, "..", "f4_atlas", "f4_map_kicontic.json")],
         "pennic": [os.path.join(HERE, "..", "a4_atlas", "a4_map_pennic.json")],
         "kipennic": [os.path.join(HERE, "..", "a4_atlas", "a4_map_kipennic.json")],
         "decaics": [os.path.join(HERE, "..", "a4_atlas", "a4_map_decaic.json"), os.path.join(HERE, "..", "a4_atlas", "a4_map_kidecaic.json"), os.path.join(HERE, "..", "a4_atlas", "a4_map_iodecaic.json"),
                     os.path.join(HERE, "..", "a4_atlas", "a4_map_kidecaic_exact.json"),
                     os.path.join(HERE, "..", "a4_atlas", "a4_map_iodecaic_exact.json")],
         "tessic": [os.path.join(HERE, "../b4d4_atlas", "b4d4_map_tessic.json")],
         "kitessic": [os.path.join(HERE, "../b4d4_atlas", "b4d4_map_kitessic.json")],
         "tessipyritic": [os.path.join(HERE, "../b4d4_atlas", "b4d4_map_tessipyritic.json")],
         "demitessic": [os.path.join(HERE, "../b4d4_atlas", "b4d4_map_demitessic.json")],
         "kidemitessic": [os.path.join(HERE, "../b4d4_atlas", "b4d4_map_kidemitessic.json")],
         "kiicoic": [os.path.join(HERE, "..", "f4_atlas", "f4_map_kiicoic.json")],
         "oxitic": [os.path.join(HERE, "..", "f4_atlas", "f4_map_oxitic.json"),
                    os.path.join(HERE, "..", "f4_atlas", "f4_map_oxitic_full.json")]}
KEEP = {"atlas", "key", "sig", "name", "seed", "beta", "where", "example", "locus"}


def sub(x, idm, field=None):
    if isinstance(x, dict):
        return {(idm.get(k, k) if field in ("shells", "outlines") else k): (v if k in KEEP else sub(v, idm, k))
                for k, v in x.items()}
    if isinstance(x, list):
        return [sub(v, idm, field) for v in x]
    if isinstance(x, str):
        return idm.get(x, x)
    return x


for group, paths in FILES.items():
    if sys.argv[1:] and group not in sys.argv[1:]:
        continue                                # (python rename_maps.py oxitic kiicoic: those groups only)
    J = json.load(open(os.path.join(HERE, f"rename_{group}.json")))
    R = J["rename"]
    by = (lambda t: t.get("key")) if J.get("by_key") else (lambda t: t["id"])   # (by shape key: a new name may be
    #                                                                               another shape's old one)
    for path in paths:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        idm = {}
        for t in d.get("types", []):
            if by(t) in R and R[by(t)][0].lower() != t["id"]:
                idm[t["id"]] = R[by(t)][0].lower()
        names = {R[by(t)][0].lower(): R[by(t)][1] for t in d.get("types", []) if by(t) in R}
        d = sub(d, idm)
        for t in d.get("types", []):
            if t["id"] in names:
                t["name"] = names[t["id"]]
        ids = [t["id"] for t in d.get("types", [])]
        assert len(ids) == len(set(ids)), f"{path}: duplicate ids after renaming {[i for i in ids if ids.count(i) > 1]}"
        json.dump(d, open(path, "w"), separators=(",", ":"))
        print(os.path.basename(path), f"{len(idm)} ids renamed")
