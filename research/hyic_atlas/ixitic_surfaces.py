"""Complete the ixitic sheets' surfaces before the exact map is cut (the walls every face and arc must lie on).

For each sheet: closure.py walks out of every region (ixitic_shapes.json's keys known); each crossing that lies on no
surface the sheet has (closure's no_surface_points) is added to the sheet's map (snub_map_ix<i>.json) as a wall point
on no surface, and missing_walls.py fits the wall's equation there (the forms of the polytope's flat cells at the point,
factored, each factor kept only if stepping off it both ways gives two different polytopes) and adds it to the sheet's
surfaces. A sheet is done when its closure finds no crossing off its surfaces.

    python ixitic_surfaces.py [2 3 4 ...]      (sheets; default those whose closure found crossings on no surface)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(script, sheet, extra=()):
    env = {**os.environ, "HYIC_SUB": f"ix{sheet}"}
    subprocess.run([sys.executable, script, *extra], cwd=HERE, env=env, check=True)


def add_points(sheet):
    C = json.load(open(os.path.join(HERE, f"closure_ix{sheet}.json")))
    path = os.path.join(HERE, f"snub_map_ix{sheet}.json")
    M = json.load(open(path))
    have = {tuple(round(v, 10) for v in w["point"]) for w in M["wall_points"]}
    new = 0
    for p in C.get("no_surface_points", []):
        k = tuple(round(v, 10) for v in p)
        if k not in have:
            have.add(k)
            M["wall_points"].append({"surface": "none (closure crossing)", "sides": [], "wall_type": -1,
                                     "point": [float(v) for v in p]})
            new += 1
    json.dump(M, open(path, "w"), indent=1)
    return new, len(C.get("no_surface_points", []))


def main():
    sheets = [int(a) for a in sys.argv[1:]] or [2, 3, 4, 5, 6, 8, 9]
    for i in sheets:
        for rnd in range(3):                            # (a new surface can reveal more walls behind it)
            run("closure.py", i)
            new, total = add_points(i)
            print(f"ix{i} round {rnd + 1}: {total} crossings on no surface, {new} new wall points", flush=True)
            if total == 0:
                break
            rep = os.path.join(HERE, f"missing_walls_ix{i}.json")
            if os.path.exists(rep):
                os.remove(rep)                          # (missing_walls.py skips a sheet with a report)
            run("missing_walls.py", i, [f"ix{i}"])
            M = json.load(open(os.path.join(HERE, f"snub_map_ix{i}.json")))
            left = sum(w["surface"].startswith("none") for w in M["wall_points"])
            print(f"ix{i}: {len(M['surfaces'])} surfaces; {left} wall points still on no surface", flush=True)


if __name__ == "__main__":
    main()
