"""The viewer map and the page (GUIDE 2-3 and 5), by the definition's `viewer`:

  * "f4_curved": a domain of one tetrahedron, from its exact map (../f4_atlas/f4_curved.py <name>): walls meshed
    inside their exact loops, cut along every curve another wall crosses; outlines solid on named lines, dashed where
    walls meet; region shells from the wall pieces; seeds; boundaries;
  * "single": a domain of one tetrahedron from the package's own exact map (symmap.single: any symmetry whose
    definition has a group);
  * "a4": the A4 builders (../a4_atlas/a4_map.py, a4_snub.py);
  * "sheets": glued sheets (ixitic): not written yet. It is the ixitic viewer, to be built here from symmap.sphere's
    results the way f4_curved builds a single domain (each sheet's faces meshed, wall pieces joined across glued
    faces, outlines, shells and seeds over the whole map).

page(S) rebuilds the family's domain page (../a4_atlas/build_page.py <family>) and copies it to docs
(../../tools/build_pages.py, which also adds the tab icon).
"""
from __future__ import annotations

import os
import subprocess
import sys

from .definition import RESEARCH

REPO = os.path.dirname(RESEARCH)


def build(S):
    if S.viewer == "f4_curved":
        subprocess.run([sys.executable, "f4_curved.py", S.name], cwd=os.path.join(RESEARCH, "f4_atlas"), check=True)
    elif S.viewer == "a4":
        subprocess.run([sys.executable, "a4_snub.py", S.name], cwd=os.path.join(RESEARCH, "a4_atlas"), check=True)
    elif S.viewer == "single":
        from .single import build as single
        single(S)
    elif S.viewer == "sheets":
        raise NotImplementedError("the viewer for glued sheets is not written yet (it is the ixitic viewer, next); "
                                  "see symmap/view.py and GUIDE sections 2-3 for what it must do")
    else:
        raise ValueError(f"unknown viewer {S.viewer!r}")


def page(S):
    subprocess.run([sys.executable, "build_page.py", S.family], cwd=os.path.join(RESEARCH, "a4_atlas"), check=True)
    subprocess.run([sys.executable, os.path.join(REPO, "tools", "build_pages.py")], cwd=REPO, check=True)
