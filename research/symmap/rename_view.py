"""Re-apply the shapes' names to a built ixitic viewer map (h4_atlas/exact/ixitic_map.json) without rebuilding it.

The viewer build (sheets.py) names each shape by its atlas key through make_hyic_page.ixitic_name, the naming the Hyic
Isogonals page uses. When only the names change (a new list, a match), this gives the map the same names the build
would: each type's id and full name from its key, every reference to an id (examples, lines, points, walls,
outlines, bounds, separates) renamed with it. The geometry is not touched.

    python -m symmap.rename_view
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)


def names(S):
    """shape key -> (id, full name, listed), as sheets.py's names_of gives them."""
    sys.path.insert(0, os.path.join(RESEARCH, "pages"))
    from symmetry_list import entries
    from make_hyic_page import ixitic_name
    LIST = entries()
    out = {}
    for a in S.shapes():
        label, full, listed, page = ixitic_name(a["name"].lower())
        short = label.split(" (")[0]
        nm_ = short.lower().replace(" ", "_")
        full_ = (full or label) + (f" (suggested rename; listed as {listed[0]}, {listed[1]})" if listed else "")
        out[a["key"]] = (nm_, full_, bool(full) and not listed and (page in LIST or a["name"].lower() in LIST))
    return out


def rename(path, by_key):
    M = json.load(open(path))
    old_new = {}
    for t in M["types"]:
        if t["key"] not in by_key:
            raise ValueError(f"type {t['id']} ({t['key']}): no atlas shape with its key")
        nm, full, listed = by_key[t["key"]]
        old_new[t["id"]] = nm
        t["name"], t["listed"] = full, listed
    new_ids = list(old_new.values())
    if len(set(new_ids)) != len(new_ids):
        raise ValueError("two shapes would get one id: " + str(sorted({n for n in new_ids if new_ids.count(n) > 1})))

    def walk(o):
        if isinstance(o, dict):
            return {(old_new.get(k, k) if isinstance(k, str) else k): walk(v) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        if isinstance(o, str):
            return old_new.get(o, o)
        return o
    keep = {k: M[k] for k in M if k not in ("types", "examples", "lines", "points", "walls", "outlines")}
    M2 = walk({k: M[k] for k in ("types", "examples", "lines", "points", "walls", "outlines") if k in M})
    M2.update(keep)
    M2 = {k: M2[k] for k in M}                          # (the keys in their order)
    json.dump(M2, open(path, "w"), separators=(",", ":") if "\n" not in open(path).read(200) else None)
    return {o: n for o, n in old_new.items() if o != n}


def main():
    sys.path.insert(0, RESEARCH)
    from symmap.definition import load
    S = load("ixitic")
    path = os.path.join(RESEARCH, "h4_atlas", "exact", "ixitic_map.json")
    ch = rename(path, names(S))
    for o, n in sorted(ch.items()):
        print(f"  {o} -> {n}")
    print(f"{len(ch)} shapes renamed in {path}")


if __name__ == "__main__":
    main()
