"""Ixitic 5[3+,4,3+]: index 10 in H4, so its domain is ten H4 chambers, the ten sheets g_i C
(../../hyic_atlas/group.py sheet_cosets). Sheet i is the chamber C itself read under g_i^-1 (ixitic) g_i (exactspec's
h4_spec: its surfaces factored over Q(sqrt5), classified by hyic_atlas/group.py with HYIC_SUB = ix<i>). Mirror k of
sheet i is glued to mirror k of sheet sigma[k][i] at the same point (../../hyic_atlas/ixitic_sheet_glue.json; every
sigma_k a fixed-point-free involution)."""
import glob
import json
import os

from symmap.definition import RESEARCH, Symmetry

HY = os.path.join(RESEARCH, "hyic_atlas")
SIGMA = json.load(open(os.path.join(HY, "ixitic_sheet_glue.json")))["sigma"]


def shapes():
    X = json.load(open(os.path.join(HY, "opt_central_ixitic.json")))["shapes"]
    for f in sorted(glob.glob(os.path.join(HY, "crossings_ix*.json"))):
        i = int(os.path.basename(f)[len("crossings_ix"):-len(".json")])
        X += [{**t, "sheet": f"ix{i}"} for t in json.load(open(f))["shapes"]]
    X += families()
    return [{"name": r["name"], "key": r["key"], "kind": r["kind"], "seed": r["seed"],
             "sheet": int(str(r["sheet"]).lstrip("ix"))} for r in X]


def families():
    """the second shapes of arrangements that are two (../../h4_atlas/ixitic_families.py): each with its own key, its
    seed, and its region's volumes or the region it lies beside."""
    try:
        return json.load(open(os.path.join(HY, "ixitic_families.json")))["shapes"]
    except FileNotFoundError:
        return []


SYMMETRY = Symmetry(
    name="ixitic", family="h4", field="sqrt5",
    sheets=[f"ixitic{i}" for i in range(10)],
    glue={(i, k): (SIGMA[k][i], k, None) for k in range(4) for i in range(10)},
    out_dir=os.path.join(RESEARCH, "h4_atlas", "exact"),
    legacy_spec=True,
    shapes=shapes,
    viewer="sheets",
)
SYMMETRY.families = families
