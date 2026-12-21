"""Re-check every stored "minimum inside the shape" for a family of equally even seeds
(decaic_atlas/optimize_seeds.flat_family), without optimising again: R and the stored seeds stay as they are, only the
status says whether the minimum is unique and, where not, how far the free edges run along the family.

The old ring check stepped 1e-5 in 40 random directions; on a line that finds a flat direction, but on a wall or in a
region the flat set is a curve (or more) through the minimum, which random directions miss (tetbotid and petbotid: R
stays 1+sqrt3/3 and 1+sqrt2/2 while one edge runs from the shortest to the longest).

    python recheck_flat.py            (all atlases; writes the json files, then run build_off_readmes.py)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_NOTE = " (not unique: R is flat along the locus there)"

STEP = r'''
import json, os, sys
import numpy as np, sympy as sp
sys.path.insert(0, %(atlas)r)
import optimize_seeds as OS
O = getattr(OS, "O", OS)
G = OS.G
rows = json.loads(sys.stdin.read())
out = []
for r in rows:
    try:
        b = np.asarray(r["best"], float); b = b / b.sum()
        seed = np.asarray(r["seed"], float); seed = seed / seed.sum()
        tol = r["hull_tol"]
        key = r.get("key") or G.label(seed, tol)[1]
        zero = [] if r["kind"] == "region" or r.get("exact_locus") else [i for i in range(4) if seed[i] < 1e-12 and b[i] < 1e-12]
        loc = [sp.sympify(t) for t in r["locus"]]
        loc = [e for e in loc if sp.expand(e.subs({O.B[i]: 0 for i in zero})) != 0]
        lf = [sp.lambdify(O.B, e, "numpy") for e in loc]
        lg = [[sp.lambdify(O.B, sp.diff(e, v), "numpy") for v in O.B] for e in loc]
        Qs = O.edge_forms(b, tol)
        fam = O.flat_family(b, Qs, lf, lg, zero, inside=lambda p: G.label(p / p.sum(), tol)[1] == key)
        out.append({"fam": fam, "text": O.flat_text(fam)})
    except Exception as e:
        out.append({"error": repr(e)[:300]})
    print("#", r["name"], out[-1], flush=True)
print(json.dumps(out))
'''

# (atlas folder, its group's env variable, json file, sub-group (by row 'sheet' where given), row field names)
DEC = {"status": "status", "best": "best", "seed": "start"}
HY = {"status": "optimized_status", "best": "optimized", "seed": "seed"}
JOBS = ([("decaic_atlas", "DECAIC_SUB", f"decaic_atlas/optimized_seeds{t}.json", s, DEC) for s, t in (("full", ""), ("ki", "_ki"), ("io", "_io"))]
        + [("contic_atlas", "CONTIC_SUB", f"contic_atlas/optimized_seeds{t}.json", s, DEC) for s, t in (("full", ""), ("ki", "_ki"), ("io", "_io"))]
        + [("tessic_atlas", "TESSIC_SUB", f"tessic_atlas/optimized_seeds{t}.json", s, DEC)
           for s, t in (("full", ""), ("ki", "_ki"), ("pyr", "_pyr"), ("demi", "_demi"), ("kidemi", "_kidemi"))]
        + [("contic_atlas", "CONTIC_SUB", f"toxitic_atlas/opt_central_{s}.json", s, HY) for s in ("tox", "ox", "oxb", "icp", "icpb")]
        + [("hyic_atlas", "HYIC_SUB", f"hyic_atlas/opt_central_{g}.json", None, HY) for g in ("ixitic", "ixoic")])


ONLY = set(filter(None, os.environ.get("RECHECK_ONLY", "").split(",")))   # (names: re-check just these, families too)


def wanted(st, name=None):
    if ONLY:
        return name in ONLY and st.startswith("minimum inside the shape")
    return st.startswith("minimum inside the shape") and "family of equally even" not in st


def main():
    lines = {}
    for g in ("ixitic", "ixoic"):
        try:
            lines.update(json.load(open(os.path.join(HERE, "hyic_atlas", f"{g}_line_equations.json")))["lines"])
        except FileNotFoundError:
            pass
    report = []
    for atlas, var, f, sub, K in JOBS:
        p = os.path.join(HERE, f)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        by = {}
        for i, r in enumerate(d["shapes"]):
            if wanted(r.get(K["status"], ""), r["name"]) and float(r.get("R") or 0) > 1 + 1e-9:
                by.setdefault(r.get("sheet") or sub, []).append(i)
        for sh, idx in by.items():
            rows = []
            for i in idx:
                r = d["shapes"][i]
                tol = r.get("hull_tol") or (1e-7 if r["kind"] == "wall" else 1e-9)
                row = {"name": r["name"], "kind": r["kind"], "best": r[K["best"]], "seed": r[K["seed"]],
                       "locus": r.get("locus") or [], "hull_tol": tol, "key": r.get("key")}
                e = lines.get(r["name"]) if atlas == "hyic_atlas" else None
                if e and "equations" in e:
                    row.update(locus=e["equations"], exact_locus=True, hull_tol=e["hull_tol"])
                rows.append(row)
            res = subprocess.run([sys.executable, "-c", STEP % {"atlas": os.path.join(HERE, atlas)}],
                                 input=json.dumps(rows), capture_output=True, text=True, cwd=os.path.join(HERE, atlas),
                                 env={**os.environ, var: sh})
            out = res.stdout.strip().splitlines()
            try:
                upd = json.loads(out[-1])
            except Exception:
                print(f, sh, "FAILED", res.stderr[-800:], flush=True)
                continue
            for i, u in zip(idx, upd):
                r = d["shapes"][i]
                if "error" in u:
                    print(f"{f} {r['name']}: error {u['error']}", flush=True)
                    continue
                r["flat_family"] = u["fam"]
                st = r[K["status"]]
                if " (not unique: a " in st and "family of equally even" in st:
                    st = "minimum inside the shape" + st[st.index(")", st.index(" (not unique: a ")) + 1:]
                if u["fam"]:
                    st = st.replace(OLD_NOTE, "")
                    head = "minimum inside the shape"
                    r[K["status"]] = head + u["text"] + st[len(head):]
                    report.append((f, r["name"], r["kind"], u["fam"]))
                else:
                    if OLD_NOTE in st:
                        print(f"{f} {r['name']}: the old check called it flat, the new one does not (kept)", flush=True)
                    r[K["status"]] = st            # (a family note from an earlier pass is dropped)
                print(f"{f} {r['name']}: {r[K['status']][:150]}", flush=True)
        json.dump(d, open(p, "w"), indent=1)
    print("\nfamilies:")
    for x in report:
        print(*x)


if __name__ == "__main__":
    main()
