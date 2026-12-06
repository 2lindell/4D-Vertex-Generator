"""The 'Tessic Isogonals' page (tessic.html, and assets/tessic_isogonals.html for the public site).

In the contic page's format (make_decaic_page.symmetry_page): one section per symmetry, the accepted list's entries for it
(symmetry_list.txt) under their names there, each written from its polychoron at its B4 / D4 domain map seed, its vertex
count checked against the list.

    python make_tessic_page.py
"""
from __future__ import annotations

import html
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from symmetry_list import name_badge  # noqa: E402  (a shape's name under its full symmetry, by its heading)
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TES = os.path.join(ROOT, "tessic_atlas")

# (each symmetry: its section, the tessic atlas's subgroup for describe.py, its order; demitessic's from the D4 maps)
SECTIONS = [("tessic", "Tessics", "full", 384), ("kitessic", "Kitessics", "ki", 192),
            ("demitessic", "Demitessics", "demi", 192), ("kidemitessic", "Kidemitessics", "kidemi", 96),
            ("tessipyritic", "Tessipyritics", "pyr", 192)]


def map_seed(group, name):
    """(beta, kind) of the list's shape on the B4 / D4 domain map of its symmetry: beta = R s (R the B4 simple roots,
    whose mirrors are the atlas's); a D4 seed in the chamber's mirror image (beta_4 < 0) folded back by beta_4 -> -beta_4,
    which normalizes D4 (congruent polychora)."""
    from symmetry_list import same_as
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "src"))
    from four_d_vertex_generator.library import fundamental_chamber_roots
    R = np.asarray(fundamental_chamber_roots("b4"), float)
    m = json.load(open(os.path.join(ROOT, "b4d4_atlas", f"b4d4_map_{group}.json")))
    T = {t["id"]: t for t in m["types"]}
    sa = same_as(name)
    for i in (name, sa and sa["id"]):
        if i and i in T and T[i].get("seed"):
            b = R @ np.array([float(x) for x in T[i]["seed"].split(",")])
            if b[3] < -1e-12:
                b[3] = -b[3]
            b = np.where(np.abs(b) < 1e-11, 0.0, b)
            return list(b / b.sum()), T[i]["dim"]
    return None


def main():
    from make_decaic_page import symmetry_page
    symmetry_page(
        SECTIONS, map_seed, "TESSIC_SUB", "Tessic Isogonals",
        "There are {total} isogonal polychora with one or more of the tessic family symmetries (B4 = [4,3,3], D4 = "
        "[3^(1,1,1)] and the groups around them) listed below, by the symmetry under which each is isogonal, with the "
        "list's name for it under that symmetry (and its name under its full symmetry beside it).",
        "Every entry is written from the polychoron itself at the seed given (β = distances to the four B4 mirrors, b1 "
        "the hexadecachoron's node and b4 the tesseract's; a seed of the B4 or D4 domain map): cells by orbit, vertices "
        "with the dualcell's face count, edges by how many faces meet there, faces by shape. Each polychoron's vertex "
        "count is checked against the list. Names and full names are from the accepted list.",
        "Made by research/pages/make_tessic_page.py from the accepted list (research/pages/symmetry_list.txt) and the "
        "B4 and D4 domain maps' seeds (research/b4d4_atlas).",
        "tessic.html", "tessic_isogonals.html", "tessic",
        lambda sub, kind: 1e-7 if (sub in ("ki", "kidemi", "pyr") and kind == "wall") else 1e-9,
        reflections=("full", "demi"))

if __name__ == "__main__":
    main()
