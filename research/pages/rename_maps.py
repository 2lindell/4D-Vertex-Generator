"""Rename shapes in built map files (the kidecaic A4 map, the kicontic F4 map) by rename_<group>.json: every type's id
and full name, and every reference to an id (walls, lines, edges, markers, shells, outlines, separates). The atlas
field keeps the atlas's own name. (python rename_maps.py)"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"kidecaic": [os.path.join(HERE, "..", "a4_atlas", "a4_map_kidecaic.json"),
                      os.path.join(HERE, "..", "a4_atlas", "a4_map_kidecaic_exact.json")],
         "kicontic": [os.path.join(HERE, "..", "f4_atlas", "f4_map_kicontic.json")]}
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
    R = json.load(open(os.path.join(HERE, f"rename_{group}.json")))["rename"]
    for path in paths:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        idm = {}
        for t in d.get("types", []):
            if t["id"] in R and R[t["id"]][0].lower() != t["id"]:
                idm[t["id"]] = R[t["id"]][0].lower()
        names = {R[t["id"]][0].lower(): R[t["id"]][1] for t in d.get("types", []) if t["id"] in R}
        d = sub(d, idm)
        for t in d.get("types", []):
            if t["id"] in names:
                t["name"] = names[t["id"]]
        ids = [t["id"] for t in d.get("types", [])]
        assert len(ids) == len(set(ids)), "duplicate ids after renaming"
        json.dump(d, open(path, "w"), separators=(",", ":"))
        print(os.path.basename(path), f"{len(idm)} ids renamed")
