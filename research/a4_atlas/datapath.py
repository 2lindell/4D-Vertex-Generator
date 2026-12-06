"""Where a symmetry's exact-map data lives: an A4 symmetry's next to the A4 atlas (a4_atlas/a4_<step>_<group>.*), an F4
one's in the F4 atlas (f4_atlas/exact/f4_<step>_<group>.*). The steps' code is shared and stays in a4_atlas.

    DP(f"a4_arcs_{group}.pkl")      # the path to use for that file
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
F4_DIR = os.path.join(os.path.dirname(HERE), "f4_atlas", "exact")
F4_GROUPS = ("kicontic", "iocontic", "oxitic", "toxitic", "icopyritic", "kiicoic", "icoic", "contic")


def _symmap_path(name):
    """The file's place for a symmetry defined in ../symmap (its out_dir), else None."""
    import sys
    root = os.path.dirname(HERE)
    try:
        if root not in sys.path:
            sys.path.insert(0, root)
        from symmap.hooks import path_for
    except ImportError:
        return None
    return path_for(name)


def DP(name: str) -> str:
    p = _symmap_path(name)
    if p:
        return p
    stem = name[3:] if name.startswith("a4_") else name
    parts = stem.replace(".", "_").split("_")
    if any(g in parts for g in F4_GROUPS):
        return os.path.join(F4_DIR, "f4_" + stem)
    return os.path.join(HERE, name)
