"""The two places the shared exact steps ask about a symmetry, answered from symmap's definitions (called by
../a4_atlas/exactspec.get and ../a4_atlas/datapath.DP). Both answer None for a group no definition claims, or one whose
definition keeps exactspec's own spec (legacy_spec), so symmetries built before this package are unchanged."""
from __future__ import annotations

import os
import re


def spec_for_group(group):
    from .definition import owner
    S, i = owner(group)
    if S is None or S.legacy_spec:
        return None
    from .spec import spec_for
    return spec_for(S, i)


def path_for(name):
    """The path for an exact step's file (a4_<step>_<group>.<ext>) of a symmetry defined here: in its out_dir."""
    from .definition import load, names
    stem = name[3:] if name.startswith("a4_") else name
    for n in names():
        S = load(n)
        if S.legacy_spec:
            continue
        for g in S.sheets:
            if re.search(rf"(^|_){re.escape(g)}([_.]|$)", stem):
                return os.path.join(S.out_dir, name)
    return None
