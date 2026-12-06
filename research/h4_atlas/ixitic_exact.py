"""Ixitic's exact map on the 3-sphere: its ten sheets' exact faces (../a4_atlas: a4_curves, a4_arcs, a4_exactmap with
group ixitic<i>) read, glued across the H4 chamber's mirrors, and checked by the symmetry.

The sphere modulo ixitic is ten H4 chambers g_i C (../hyic_atlas/group.py sheet_cosets); sheet i is the chamber C under
the conjugate g_i^-1 (ixitic) g_i. A point y on C's mirror k, seen from sheet i, is the point g_i y; beyond the mirror
lies g_i r_k C = e g_j C (e in ixitic, j = sigma[k][i], ../hyic_atlas/ixitic_sheet_glue.json), and the point beyond,
brought back by e, is y again, approached from inside C on sheet j. So the face of sheet i on mirror k is the face of
sheet j on mirror k, the same points of the sphere:

  * the check by the symmetry: every face on a mirror of sheet i has its twin on sheet sigma[k][i], with the same loop
    (its arcs, exact on both sheets independently) and the same reading;
  * the gluing: a mirror face that is no wall joins the piece inside it on sheet i to the piece inside it on sheet j.

On each sheet the arrangement's pieces are named by their signs on every surface (as f4_signmap); each piece is read at
points just off two of its faces (they must agree: a piece is one region), each face at its deepest point (one reading).
A face is a wall where its reading is not its pieces' region; otherwise it joins them. Regions on the sphere are the
pieces joined across faces that are no wall, mirror faces included; each must read one shape.

    python ixitic_exact.py [sheets]     -> exact/ixitic_exact.json (checks, regions, walls), exact/ixitic_exact.pkl
Readings are kept in exact/ixitic_reads_<i>.pkl, so a stopped run goes on where it was.

The work is done by the generic package (../symmap: sphere.main, arc_reads, point_reads, with symmap/symmetries/
ixitic.py's definition); this file keeps the old commands:

    python ixitic_exact.py [sheets] | arcs [sheets] | points [sheets]      (= python -m symmap ixitic sphere|lines|points)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from symmap import sphere  # noqa: E402
from symmap.definition import load  # noqa: E402

S = load("ixitic")

if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd in (["arcs"], ["points"]):
        sheets = [int(a) for a in sys.argv[2:]] or None
        (sphere.arc_reads if cmd == ["arcs"] else sphere.point_reads)(S, sheets)
    else:
        sphere.main(S, [int(a) for a in sys.argv[1:]] or None)
